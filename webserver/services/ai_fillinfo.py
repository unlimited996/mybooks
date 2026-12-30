#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
import logging
import re
import time
from webserver.i18n import _

from webserver import loader, utils
from webserver.base import modules as feature_modules
from webserver.base.html_sanitize import sanitize_book_comments
from webserver.assistant.book_ai_client import AIBookInfo, BookAIClient
from webserver.constants import CALIBRE_COLUMN_CATEGORY, CALIBRE_COLUMN_CATALOG
from webserver.services import AsyncService
from webserver.services.background_service import BackgroundService, BackgroundTask
from webserver.plugins.meta.douban import str2date

CONF = loader.get_settings()

#: AI 更新成功后追加的标签，便于事后按标签筛选、排查异常更新
AI_UPDATE_TAG = "AI更新信息"
#: 搜索参考全部低相关/作者冲突/目录不一致时追加的标签；
#: 带此标签的书批量默认跳过（不搜索不调模型），人工核对后移除标签或用单书强制更新重试
AI_REVIEW_TAG = "AI待复核"
#: 新简介低于该字数视为「明显不完整」，不允许覆盖原简介
SUMMARY_MIN_CHARS = 50


class AIFillInfoService(AsyncService):
    def __init__(self):
        self.count_total = 0
        self.count_skip = 0
        self.count_done = 0
        self.count_fail = 0
        self.is_running = False
        self.current_book_id = None
        self.start_time = None
        self.task_id = None
        self.cancel_requested = False
        AsyncService.__init__(self)

    def status(self):
        return {
            "is_running": self.is_running,
            "current_book_id": self.current_book_id,
            "start_time": self.start_time,
            "count_total": self.count_total,
            "count_skip": self.count_skip,
            "count_done": self.count_done,
            "count_fail": self.count_fail,
            "task_id": self.task_id,
        }

    def cancel(self):
        """请求中断当前 AI 更新任务。"""
        if not self.is_running:
            return False
        self.cancel_requested = True
        return True

    def _make_client(self) -> BookAIClient:
        return BookAIClient()

    @staticmethod
    def _language_hint(mi) -> str:
        try:
            languages = getattr(mi, "languages", None) or []
            if isinstance(languages, str):
                languages = [languages]
            if isinstance(languages, (list, tuple)) and languages:
                code = str(languages[0]).strip()
            else:
                code = ""
            if not code:
                # 与导入/扫描逻辑一致：书没有语言时使用站点默认语言，避免输出语言随机
                code = str(CONF.get("DEFAULT_LANGUAGE", "zho") or "").strip()
            if not code or not re.fullmatch(r"[A-Za-z0-9-]{2,20}", code):
                return ""
            name = code
            try:
                from webserver.handlers.meta import LanguageNameUtil
                name = LanguageNameUtil.get_language_name(code)
            except Exception:
                name = code
            if code == "zha":
                name = "繁體中文"
            if name and name != code:
                return f"{name} ({code})"
            return code
        except Exception:
            return ""

    def _missing_api_key_msg(self) -> str:
        # 模块关闭时直接拒绝：入口虽已隐藏，队列里的旧任务/脚本调用也不应继续跑
        if self._module_disabled():
            return _("AI 功能已关闭")
        if not CONF.get("AI_ENABLED"):
            return _("AI 助手未启用，需要到系统设置中启用")
        if not CONF.get("AI_DEEPSEEK_API_KEY"):
            return _("请先在系统管理中设置 DeepSeek API 密钥")
        return ""

    def _apply_ai_info(self, book_id: int, info: AIBookInfo) -> tuple:
        """返回 (是否成功, 失败原因)。写库前重读元数据并过三重校验，校验不过不写。"""
        allow_category = CONF.get("AI_ALLOW_SET_CATEGORY", True)
        try:
            # 搜索可能持续数分钟，写库前重新读取，避免用旧快照覆盖这期间的其他编辑
            mi = self.db.get_metadata(book_id, index_is_id=True)
        except Exception as e:
            logging.error("[AIFill] Failed to read metadata before apply id=%d: %s", book_id, e)
            return False, _("读取书籍元数据失败")

        valid, reject_reason = self._validate_ai_info(book_id, mi, info)
        if not valid:
            return False, reject_reason

        try:
            # 标签是「追加」而不是替换：保留书库原有标签（如「精校」「网络小说」），
            # 只把 AI 新给出的标签补进去，避免一次 AI 更新把人工整理过的标签冲掉。
            # 同时无条件打上 AI_UPDATE_TAG，便于事后按标签筛选、排查异常更新。
            merged = list(mi.tags or [])
            lowered = {str(t).strip().lower() for t in merged}
            for tag in list(info.tags or []) + [AI_UPDATE_TAG]:
                value = str(tag).strip()
                if value and value.lower() not in lowered:
                    merged.append(value)
                    lowered.add(value.lower())
            mi.tags = merged
            if info.summary:
                mi.comments = sanitize_book_comments(info.comments)
            elif info.author_intro and not (mi.comments or "").strip():
                # 只有作者简介时，不用它覆盖已有的原书简介
                mi.comments = sanitize_book_comments(info.comments)
            if info.category and allow_category:
                mi.set(CALIBRE_COLUMN_CATEGORY, info.category)
            if info.authors:
                mi.authors = [utils.super_strip(a) for a in info.authors]
            if info.pubdate:
                parsed_pubdate = str2date(info.pubdate)
                if parsed_pubdate:
                    mi.pubdate = parsed_pubdate
            # 与互联网同步对齐：出版社 / ISBN / 丛书有值才写，空值不覆盖原数据
            if info.publisher:
                mi.publisher = utils.super_strip(info.publisher)
            if info.isbn and BookAIClient._is_valid_isbn(info.isbn):
                mi.isbn = utils.super_strip(info.isbn)
            if info.series:
                mi.series = utils.super_strip(info.series)
                if not mi.series_index:
                    mi.series_index = 1.0

            self.db.set_metadata(book_id, mi, ignore_errors=True, force_changes=True)
            # 封面不在 set_metadata 里：单独写，失败不影响文字元数据
            if info.cover_data and info.cover_data[1]:
                try:
                    self.db.set_cover(book_id, info.cover_data[1])
                except Exception as cover_err:
                    logging.warning("[AIFill] Failed to set cover for id=%d: %s", book_id, cover_err)
            if info.category and allow_category:
                try:
                    self.db.new_api.set_field(CALIBRE_COLUMN_CATEGORY, {book_id: info.category})
                except Exception as cache_err:
                    logging.warning(
                        "[AIFill] Failed to update category cache for id=%d: %s",
                        book_id,
                        cache_err,
                    )

            logging.info(
                "[AIFill] Updated book id=%d: category=%s, tags=%s, authors=%s",
                book_id,
                info.category,
                info.tags,
                info.authors
            )
            try:
                from webserver.services.book_explore_index_service import BookExploreIndexService

                BookExploreIndexService.get().enqueue_book(book_id)
            except Exception:
                logging.exception("[book_explore_index] enqueue after ai fill failed book_id=%s", book_id)
            return True, ""
        except Exception as e:
            logging.error("[AIFill] Failed to write metadata for id=%d: %s", book_id, e)
            return False, _("写入元数据失败")

    def _should_skip(self, mi) -> tuple:
        """批量更新（force=False）时的跳过判定，返回 (是否跳过, 原因)。

        两条规则都不搜索、不调模型，零 token：
        1. 带「AI待复核」标签：此前已判定参考无法可靠匹配，等待人工核对；
        2. 带「AI更新信息」标签且信息完整：已成功更新过，无需重复消耗。
        带更新标签但信息仍不完整的（如简介仍缺失）不跳过，允许再次补全。
        """
        tags = {str(t).strip() for t in (getattr(mi, "tags", None) or [])}
        if AI_REVIEW_TAG in tags:
            return True, _("已标记「AI待复核」，人工核对后移除该标签或用单书强制更新重试")
        if AI_UPDATE_TAG in tags and self._info_complete(mi):
            return True, _("信息完整且已完成过 AI 更新，跳过")
        return False, ""

    @classmethod
    def _info_complete(cls, mi) -> bool:
        """信息完整 = 作者有效（非空/佚名/未知）+ 简介达到基本长度 + 有封面。"""
        if not BookAIClient.has_effective_author(getattr(mi, "authors", None) or []):
            return False
        if len(cls._plain_text(getattr(mi, "comments", "") or "")) < SUMMARY_MIN_CHARS:
            return False
        return bool(getattr(mi, "has_cover", False))

    def _local_chapters(self, mi) -> list:
        """书库已有目录的前 10 章（供调模型前的章节前置校验）。"""
        try:
            chapters = self._parse_catalog_chapters(mi.get(CALIBRE_COLUMN_CATALOG, "") or "")
            return BookAIClient._chapter_titles_for_compare(chapters)[:10]
        except Exception:
            return []

    @staticmethod
    def _needs_review(client) -> bool:
        """本次失败是否属于「参考无法可靠匹配」的前置拦截（应打待复核标签）。"""
        return getattr(client, "last_reject_code", "") in BookAIClient.REVIEW_REJECT_CODES

    def _mark_review_needed(self, book_id: int) -> bool:
        """只追加「AI待复核」标签，不改动其他任何字段；失败不影响主流程。"""
        try:
            mi = self.db.get_metadata(book_id, index_is_id=True)
            tags = list(mi.tags or [])
            if AI_REVIEW_TAG in {str(t).strip() for t in tags}:
                return True
            tags.append(AI_REVIEW_TAG)
            mi.tags = tags
            self.db.set_metadata(book_id, mi, ignore_errors=True, force_changes=True)
            logging.info("[AIFill] Mark review-needed id=%d", book_id)
            return True
        except Exception as e:
            logging.error("[AIFill] Failed to mark review-needed id=%d: %s", book_id, e)
            return False

    # ------------------------------------------------------------------
    # 写入前校验：作者严格一致 / 前十章逐项比对 / 简介完整性。
    # 目标：AI 或搜索源把「其他作者的同名作品」当成本书时（如《我是一具尸体》），
    # 宁可拒绝更新，也不能用错误信息覆盖书库原有数据。
    # ------------------------------------------------------------------

    # 章节工具已下沉到 BookAIClient（供调模型前的目录前置校验复用），
    # 此处保留委托，维持既有调用与测试不变。
    @classmethod
    def _cn_num_to_int(cls, text):
        return BookAIClient._cn_num_to_int(text)

    @classmethod
    def _norm_chapter_title(cls, title):
        return BookAIClient._norm_chapter_title(title)

    @staticmethod
    def _parse_catalog_chapters(catalog_text):
        return BookAIClient._parse_catalog_chapters(catalog_text)

    @classmethod
    def _chapters_consistent(cls, local_chapters, remote_chapters):
        return BookAIClient._chapters_consistent(local_chapters, remote_chapters)

    @staticmethod
    def _plain_text(html_text) -> str:
        text = re.sub(r"<[^>]+>", "", str(html_text or ""))
        return re.sub(r"\s+", "", text)

    @classmethod
    def _summary_usable(cls, mi, summary) -> tuple:
        """新简介是否允许覆盖原简介。返回 (可用, 不可用原因)。

        拒绝场景：为空、明显不完整（过短/省略号结尾/占位语）、
        明确指向其他作品、或明显短于已有的完整原简介。
        """
        text = str(summary or "").strip()
        # 源站简介常被截断且以省略号结尾（豆瓣 API 等）：剥掉尾部截断标记后
        # 内容仍达到最短简介门槛时按排版清理保留，避免整段简介被弃用
        stripped = re.sub(r"(?:…+|\.{3,})\s*$", "", text).strip()
        if stripped != text and len(cls._plain_text(stripped)) >= SUMMARY_MIN_CHARS:
            text = stripped
        plain = cls._plain_text(text)
        if not plain:
            return False, _("简介为空")
        if len(plain) < SUMMARY_MIN_CHARS:
            return False, _("新简介过短（%d 字），疑似不完整") % len(plain)
        if re.search(r"(…|\.{3})$", text):
            return False, _("新简介以省略号结尾，疑似不完整")
        if re.search(r"(暂无简介|信息不足|无法确定|未找到|无法获取|未知简介)", plain):
            return False, _("新简介为占位内容")
        # 简介明确提到其他书名且全文未提及本书书名 → 与当前作品不匹配
        title_norm = BookAIClient._norm_title(getattr(mi, "title", ""))
        refs = [BookAIClient._norm_title(r) for r in re.findall(r"《([^》]{1,80})》", text)]
        refs = [r for r in refs if r]
        if refs and title_norm and all(r != title_norm for r in refs):
            if title_norm not in BookAIClient._norm_title(text):
                return False, _("新简介提及的作品与当前书籍不一致")
        # 原简介已较完整时，拒绝被明显更短的新简介覆盖
        old_plain = cls._plain_text(getattr(mi, "comments", "") or "")
        if old_plain and len(plain) < 200 and len(plain) < len(old_plain) * 0.5:
            return False, _("新简介明显短于原简介，保留原简介")
        return True, ""

    def _validate_ai_info(self, book_id: int, mi, info: AIBookInfo) -> tuple:
        """写入前综合校验。返回 (允许更新, 拒绝原因)。

        - 作者：书库作者有效（非空/佚名/未知）时，AI 返回作者必须一致，否则禁止更新；
        - 章节：新旧数据都能拿到前十章名单时逐项比对，不一致禁止更新；
        - 简介：缺失/不完整/不匹配时不禁止整本更新，但剥离 summary，不覆盖原简介。
        """
        try:
            if not BookAIClient.authors_match(mi.authors or [], info.authors or []):
                reason = _("作者不一致（书库：%s / AI：%s），已阻止更新") % (
                    "、".join(mi.authors or []) or _("空"),
                    "、".join(info.authors or []) or _("空"),
                )
                logging.warning(
                    "[AIFill] Reject id=%d title=%s: author mismatch (db=%s ai=%s)",
                    book_id, mi.title, mi.authors, info.authors,
                )
                return False, reason

            local_chapters = self._parse_catalog_chapters(mi.get(CALIBRE_COLUMN_CATALOG, "") or "")
            if not self._chapters_consistent(local_chapters, info.chapters):
                reason = _("AI 返回作品的前十章与本书目录不一致，已阻止更新")
                logging.warning(
                    "[AIFill] Reject id=%d title=%s: chapter mismatch (db=%s ai=%s)",
                    book_id, mi.title, local_chapters[:10], info.chapters[:10],
                )
                return False, reason

            if info.summary:
                usable, why = self._summary_usable(mi, info.summary)
                if not usable:
                    logging.warning("[AIFill] Drop summary id=%d title=%s: %s", book_id, mi.title, why)
                    info.summary = ""
        except Exception as e:
            # 校验自身出错时宁可不更新，也不能带着疑问写库
            logging.error("[AIFill] Validate error id=%d: %s", book_id, e)
            return False, _("更新前校验异常，已阻止更新")
        return True, ""

    def start_batch(self, idlist: list) -> bool:
        """同步抢占运行状态，避免两个请求同时入队。"""
        if self.is_running:
            return False
        self.is_running = True
        self.cancel_requested = False
        self.start_time = time.time()
        self.count_total = 0
        self.count_skip = 0
        self.count_done = 0
        self.count_fail = 0
        self.current_book_id = None
        self.task_id = None
        try:
            self.fill_all(idlist)
        except Exception:
            self.is_running = False
            raise
        return True

    @AsyncService.register_function
    def fill_one(self, book_id: int, force: bool = False) -> dict:
        missing_msg = self._missing_api_key_msg()
        if missing_msg:
            logging.warning("[AIFill] %s", missing_msg)
            return {"status": "fail", "msg": missing_msg}

        try:
            mi = self.db.get_metadata(book_id, index_is_id=True)
        except Exception as e:
            msg = _("读取书籍元数据失败")
            logging.error(f"[AIFill] Failed:{e}")
            return {"status": "fail", "msg": msg}

        if not force:
            skip, skip_reason = self._should_skip(mi)
            if skip:
                logging.info("[AIFill] Skip book id=%d: %s", book_id, skip_reason)
                return {"status": "skip", "msg": skip_reason}

        try:
            client = self._make_client()
        except ValueError as e:
            return {"status": "fail", "msg": str(e)}

        authors = list(mi.authors) if mi.authors else []
        info = client.get_book_info(
            title=mi.title,
            authors=authors,
            isbn=mi.isbn or "",
            language=self._language_hint(mi),
            search_mode="deep",
            local_chapters=self._local_chapters(mi),
        )

        if info is None:
            msg = getattr(client, "last_reject_reason", "") or _("AI 调用失败（接口异常或返回格式无法解析），请查看日志")
            if self._needs_review(client):
                self._mark_review_needed(book_id)
                msg += _("（已标记「AI待复核」，后续批量更新将跳过本书）")
            logging.warning("[AIFill] %s book_id=%s", msg, book_id)
            return {"status": "fail", "msg": msg}
        if not info.is_valid():
            # 模型按提示词「信息不足就留空」返回了空分类/空标签，
            # 与接口失败区分开，避免都显示同一句无法排查的提示。
            msg = _("AI 判定该书信息不足，未生成分类/标签")
            logging.warning("[AIFill] %s book_id=%s title=%s", msg, book_id, mi.title)
            return {"status": "fail", "msg": msg}

        if self._module_disabled() or not CONF.get("AI_ENABLED"):
            msg = _("AI 功能已关闭")
            logging.warning("[AIFill] %s", msg)
            return {"status": "fail", "msg": msg}

        ok, apply_msg = self._apply_ai_info(book_id, info)
        if ok:
            return {
                "status": "ok",
                "msg": _("AI 更新成功"),
                "category": info.category,
                "tags": info.tags,
            }
        return {"status": "fail", "msg": apply_msg or _("写入元数据失败")}

    def _module_disabled(self) -> bool:
        return not feature_modules.module_enabled(feature_modules.MODULE_AI)

    @AsyncService.register_service
    def fill_all(self, idlist: list, force: bool = False):
        # worker 内任何异常都不能让 is_running 永久卡在 True
        self.is_running = True
        try:
            self._run_fill_all(idlist, force)
        finally:
            self.is_running = False
            self.current_book_id = None
            self.task_id = None

    def _run_fill_all(self, idlist: list, force: bool = False):
        missing_msg = self._missing_api_key_msg()
        if missing_msg:
            logging.warning("[AIFill] %s", missing_msg)
            try:
                task = BackgroundService().update_task(
                    service_type=BackgroundTask.SERVICE_TYPE_AI_FILL,
                    service_item=_("AI 更新"),
                    progress=0,
                    progress_data={
                        "total": len(idlist),
                        "done": 0,
                        "skip": 0,
                        "fail": 0,
                    },
                )
                self.task_id = task.id
                self._finish_task(failed=True, error_msg=missing_msg)
            except Exception as e:
                logging.error("[AIFill] Failed to create background task: %s", e)
                self.is_running = False
                self.current_book_id = None
                self.task_id = None
            return

        self.start_time = time.time()
        self.count_total = len(idlist)
        self.count_skip = 0
        self.count_done = 0
        self.count_fail = 0

        # 创建后台任务
        try:
            task = BackgroundService().update_task(
                service_type=BackgroundTask.SERVICE_TYPE_AI_FILL,
                service_item=_("AI 更新"),
                progress=0,
                progress_data={
                    "total": self.count_total,
                    "done": 0,
                    "skip": 0,
                    "fail": 0,
                },
            )
            self.task_id = task.id
        except Exception as e:
            logging.error("[AIFill] Failed to create background task: %s", e)
            self.task_id = None

        try:
            client = self._make_client()
        except ValueError as e:
            logging.error("[AIFill] Cannot start fill_all: %s", e)
            self._finish_task(failed=True, error_msg=str(e))
            return

        batch_size = 5  # 每批处理数量（AI 调用有延迟，不宜过大）

        for batch_start in range(0, len(idlist), batch_size):
            if self.cancel_requested:
                break
            # 运行期间管理员关闭 AI 模块：在批次边界停下，避免继续产生外部调用与元数据写入
            if self._module_disabled() or not CONF.get("AI_ENABLED"):
                logging.warning("[AIFill] AI module disabled while task running, stop")
                self._finish_task(failed=True, error_msg=_("AI 功能已关闭"))
                return
            batch_ids = idlist[batch_start: batch_start + batch_size]
            pending = []
            for book_id in batch_ids:
                if self.cancel_requested:
                    break
                self.current_book_id = book_id
                try:
                    mi = self.db.get_metadata(book_id, index_is_id=True)
                    skip, skip_reason = (False, "") if force else self._should_skip(mi)
                    if skip:
                        logging.info("[AIFill] Skip book id=%d: %s", book_id, skip_reason)
                        self.count_skip += 1
                    else:
                        pending.append((book_id, mi))
                except Exception as e:
                    logging.error("[AIFill] Failed to read metadata id=%d: %s", book_id, e)
                    self.count_fail += 1

            updates = []
            for book_id, mi in pending:
                if self.cancel_requested:
                    break
                if self._module_disabled() or not CONF.get("AI_ENABLED"):
                    logging.warning("[AIFill] AI module disabled while task running, stop")
                    self._finish_task(failed=True, error_msg=_("AI 功能已关闭"))
                    return
                authors = list(mi.authors) if mi.authors else []
                try:
                    info = client.get_book_info(
                        title=mi.title,
                        authors=authors,
                        isbn=mi.isbn or "",
                        language=self._language_hint(mi),
                        search_mode="deep",
                        local_chapters=self._local_chapters(mi),
                    )
                    if info and info.is_valid():
                        updates.append((book_id, info))
                    else:
                        reject_reason = getattr(client, "last_reject_reason", "")
                        if self._needs_review(client):
                            self._mark_review_needed(book_id)
                        logging.warning(
                            "[AIFill] AI returned no valid info for id=%d title=%s%s",
                            book_id,
                            mi.title,
                            ("：" + reject_reason) if reject_reason else "",
                        )
                        self.count_fail += 1
                except Exception as e:
                    logging.error("[AIFill] AI call failed for id=%d: %s", book_id, e)
                    self.count_fail += 1

            for book_id, info in updates:
                if self._module_disabled() or not CONF.get("AI_ENABLED"):
                    logging.warning("[AIFill] AI module disabled before apply, stop")
                    self._finish_task(failed=True, error_msg=_("AI 功能已关闭"))
                    return
                ok, apply_msg = self._apply_ai_info(book_id, info)
                if ok:
                    self.count_done += 1
                else:
                    logging.warning("[AIFill] Apply failed/rejected id=%d: %s", book_id, apply_msg)
                    self.count_fail += 1
            self._update_task_progress()
        self._finish_task(cancelled=self.cancel_requested)

    def _update_task_progress(self):
        if not self.task_id:
            return
        try:
            processed = self.count_done + self.count_skip + self.count_fail
            progress = int(processed * 100 / self.count_total) if self.count_total else 100
            BackgroundService().update_progress(
                task_id=self.task_id,
                progress=progress,
                progress_data={
                    "total": self.count_total,
                    "done": self.count_done,
                    "skip": self.count_skip,
                    "fail": self.count_fail,
                    "current_book_id": self.current_book_id,
                },
            )
        except Exception as e:
            logging.error("[AIFill] Failed to update task progress: %s", e)

    def _finish_task(self, failed: bool = False, error_msg: str = "", cancelled: bool = False):
        if self.task_id:
            try:
                if cancelled:
                    BackgroundService().cancel_task(task_id=self.task_id)
                else:
                    # complete_task 传入 error_message 时会将状态设为 FAILED
                    BackgroundService().complete_task(
                        task_id=self.task_id,
                        error_message=error_msg if failed else None,
                    )
            except Exception as e:
                logging.error("[AIFill] Failed to finish task: %s", e)

        self.is_running = False
        self.current_book_id = None
        self.task_id = None
