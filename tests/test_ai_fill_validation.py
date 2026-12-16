# -*- coding: UTF-8 -*-
"""AI 更新信息的匹配与写库校验测试。

覆盖：
- 作者严格匹配（空/佚名/未知不强制；主作者必须一致；西文词序兼容）
- 参考信息作者预过滤与调模型前拦截（错配时零 token 消耗）
- 前十章逐项比对（名称 + 顺序，中文数字等价归一）
- 简介完整性/匹配性校验（不覆盖原简介）
- _apply_ai_info 的拒绝写入与「AI更新信息」标签
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from webserver.assistant.book_ai_client import AIBookInfo, BookAIClient
from webserver.constants import CALIBRE_COLUMN_CATALOG
from webserver.services.ai_fillinfo import (
    AI_REVIEW_TAG,
    AI_UPDATE_TAG,
    AIFillInfoService,
)


def make_client():
    """带计数假 client 的 BookAIClient，用于验证拦截时不发起模型调用。"""
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content='{"category": "小说", "authors": ["张三"], "summary": "简介"}'),
                    finish_reason="stop",
                )]
            )

    fake = SimpleNamespace(
        base_url="https://api.deepseek.com",
        chat=SimpleNamespace(completions=FakeCompletions()),
    )
    client = BookAIClient(url="https://api.deepseek.com", key="k", model="deepseek-flash", client=fake)
    return client, calls


def ref_book(title, authors, source="豆瓣"):
    return SimpleNamespace(title=title, authors=authors, source=source)


class AuthorMatchTest(unittest.TestCase):
    def test_placeholder_authors_are_not_enforced(self):
        for old in ([], [""], ["佚名"], ["未知"], ["Unknown"], ["anonymous"]):
            self.assertTrue(BookAIClient.authors_match(old, ["任意作者"]), old)

    def test_same_author_passes(self):
        self.assertTrue(BookAIClient.authors_match(["张三"], ["张三"]))
        self.assertTrue(BookAIClient.authors_match(["张三 著"], ["张三"]))
        self.assertTrue(BookAIClient.authors_match(["[英] 罗琳"], ["罗琳"]))

    def test_different_author_rejected(self):
        # 《我是一具尸体》被错配为其他作者同名作品的场景
        self.assertFalse(BookAIClient.authors_match(["真正的作者"], ["另一个作者"]))
        self.assertFalse(BookAIClient.authors_match(["张三"], ["张三丰"]))

    def test_effective_original_author_requires_ai_author(self):
        self.assertFalse(BookAIClient.authors_match(["张三"], []))
        self.assertFalse(BookAIClient.authors_match(["张三"], ["佚名"]))

    def test_multi_author_order_and_subset(self):
        self.assertTrue(BookAIClient.authors_match(["张三", "李四"], ["李四", "张三"]))
        self.assertTrue(BookAIClient.authors_match(["张三", "李四"], ["张三"]))
        self.assertFalse(BookAIClient.authors_match(["张三", "李四"], ["王五"]))

    def test_western_name_word_order(self):
        self.assertTrue(BookAIClient.authors_match(["J. K. Rowling"], ["Rowling, J. K."]))
        self.assertFalse(BookAIClient.authors_match(["J. K. Rowling"], ["Stephen King"]))

    def test_no_substring_matching(self):
        self.assertFalse(BookAIClient.authors_match(["江南"], ["江南春色"]))


class ReferenceFilterTest(unittest.TestCase):
    def test_conflicting_author_detected(self):
        books = [ref_book("我是一具尸体", ["别人的作者"]), ref_book("无关书", ["张三"])]
        self.assertTrue(BookAIClient._references_author_conflict(books, "我是一具尸体", ["本书作者"]))

    def test_matched_author_not_conflict(self):
        books = [ref_book("我是一具尸体", ["本书作者"])]
        self.assertFalse(BookAIClient._references_author_conflict(books, "我是一具尸体", ["本书作者"]))

    def test_unknown_reference_author_not_conflict(self):
        books = [ref_book("我是一具尸体", [])]
        self.assertFalse(BookAIClient._references_author_conflict(books, "我是一具尸体", ["本书作者"]))

    def test_placeholder_original_author_not_conflict(self):
        books = [ref_book("我是一具尸体", ["任何作者"])]
        self.assertFalse(BookAIClient._references_author_conflict(books, "我是一具尸体", ["佚名"]))

    def test_pick_references_excludes_other_authors(self):
        books = [
            ref_book("我是一具尸体", ["别人的作者"]),
            ref_book("我是一具尸体", ["本书作者"]),
        ]
        picked = BookAIClient._pick_references(books, "我是一具尸体", authors=["本书作者"])
        self.assertEqual(len(picked), 1)
        self.assertEqual(picked[0].authors, ["本书作者"])

    def test_pick_references_never_falls_back_to_mismatch(self):
        books = [ref_book("我是一具尸体", ["别人的作者"])]
        picked = BookAIClient._pick_references(books, "我是一具尸体", authors=["本书作者"])
        self.assertEqual(picked, [])

    @patch("webserver.assistant.book_ai_client.BookSearch.search_books")
    def test_conflict_rejected_before_model_call(self, mock_search):
        mock_search.return_value = [ref_book("我是一具尸体", ["别人的作者"])]
        client, calls = make_client()
        info = client.get_book_info("我是一具尸体", ["本书作者"], search_mode="fast")
        self.assertIsNone(info)
        self.assertEqual(len(calls), 0, "作者冲突时不得消耗模型 token")
        self.assertIn("作者", client.last_reject_reason)

    @patch("webserver.assistant.book_ai_client.BookSearch.search_books")
    def test_matched_reference_proceeds(self, mock_search):
        mock_search.return_value = [ref_book("我是一具尸体", ["本书作者"])]
        client, calls = make_client()
        info = client.get_book_info("我是一具尸体", ["本书作者"], search_mode="fast")
        self.assertIsNotNone(info)
        self.assertEqual(len(calls), 1)
        # 提示词要求模型核对作者身份
        system_message = calls[0]["messages"][0]["content"]
        self.assertIn("同名作品", system_message)

    @patch("webserver.assistant.book_ai_client.BookSearch.search_books", return_value=[])
    def test_empty_search_still_works(self, _mock):
        client, calls = make_client()
        info = client.get_book_info("书名", ["作者"], search_mode="fast")
        self.assertIsNotNone(info)
        self.assertEqual(len(calls), 1)


class ChapterCheckTest(unittest.TestCase):
    def test_parse_catalog(self):
        catalog = "- 第一卷 开始\n  - 第一章 重生\n  - 第二章 尸体\n- 第二卷 变化"
        chapters = AIFillInfoService._parse_catalog_chapters(catalog)
        self.assertEqual(chapters, ["第一卷 开始", "第一章 重生", "第二章 尸体", "第二卷 变化"])

    def test_volume_and_intro_ignored_for_comparison(self):
        chapters = ["第%d章 标题" % i for i in range(1, 11)]
        local = ["内容简介：一本书", "第一卷 开始"] + chapters
        self.assertTrue(AIFillInfoService._chapters_consistent(local, chapters))
        mismatched = list(chapters)
        mismatched[2] = "第3章 完全另一本书"
        self.assertFalse(AIFillInfoService._chapters_consistent(local, mismatched))

    def test_consistent_with_chinese_numerals(self):
        local = ["第一章 重生", "第二章 尸体", "第三章 夜行"]
        remote = ["第1章 重生", "第2章 尸体", "第3章 夜行"]
        self.assertTrue(AIFillInfoService._chapters_consistent(local, remote))

    def test_different_order_rejected(self):
        local = ["第一章 重生", "第二章 尸体", "第三章 夜行"]
        remote = ["第二章 尸体", "第一章 重生", "第三章 夜行"]
        self.assertFalse(AIFillInfoService._chapters_consistent(local, remote))

    def test_different_title_rejected(self):
        local = ["第一章 重生", "第二章 尸体", "第三章 夜行"]
        remote = ["第一章 重生", "第二章 尸体", "第三章 完全另一本书"]
        self.assertFalse(AIFillInfoService._chapters_consistent(local, remote))

    def test_insufficient_chapters_not_blocking(self):
        self.assertTrue(AIFillInfoService._chapters_consistent(["第一章 重生"], ["第一章 重生", "第二章 x", "第三章 y"]))
        self.assertTrue(AIFillInfoService._chapters_consistent([], ["第一章 重生", "第二章 x", "第三章 y"]))
        self.assertTrue(AIFillInfoService._chapters_consistent(["第一章 重生", "第二章 x", "第三章 y"], []))

    def test_only_first_ten_compared(self):
        local = ["第%d章 标题" % i for i in range(1, 12)]
        remote = ["第%d章 标题" % i for i in range(1, 10)] + ["第十章 标题", "第十一章 完全不同"]
        self.assertTrue(AIFillInfoService._chapters_consistent(local, remote))

    def test_fullwidth_digits_normalized(self):
        local = ["第１章 重生", "第２章 尸体", "第３章 夜行"]
        remote = ["第1章 重生", "第2章 尸体", "第3章 夜行"]
        self.assertTrue(AIFillInfoService._chapters_consistent(local, remote))


class FakeMetadata:
    def __init__(self, title="我是一具尸体", authors=None, comments="", tags=None, catalog=""):
        self.title = title
        self.authors = authors if authors is not None else ["本书作者"]
        self.comments = comments
        self.tags = list(tags or [])
        self.pubdate = None
        self.publisher = ""
        self.isbn = ""
        self.series = ""
        self.series_index = None
        self._custom = {CALIBRE_COLUMN_CATALOG: catalog}

    def get(self, key, default=None):
        return self._custom.get(key, default)

    def set(self, key, value):
        self._custom[key] = value


class FakeDB:
    def __init__(self, mi):
        self._mi = mi
        self.saved = []
        self.new_api = SimpleNamespace(set_field=lambda *a, **k: None)

    def get_metadata(self, book_id, index_is_id=True):
        return self._mi

    def set_metadata(self, book_id, mi, **kwargs):
        self.saved.append((book_id, mi))

    def set_cover(self, book_id, data):
        pass


LONG_SUMMARY = "这是一段完整的原书简介。" * 10


class SummaryCheckTest(unittest.TestCase):
    def _mi(self, comments=""):
        return FakeMetadata(comments=comments)

    def test_empty_or_short_rejected(self):
        self.assertFalse(AIFillInfoService._summary_usable(self._mi(), "")[0])
        self.assertFalse(AIFillInfoService._summary_usable(self._mi(), "太短了")[0])

    def test_ellipsis_ending_trimmed_when_substantive(self):
        # 源站简介常被 API 截断且以省略号结尾（豆瓣等）：剥掉尾部截断标记后
        # 内容仍达到最短简介门槛时按排版清理保留，避免整段简介被弃用
        self.assertTrue(AIFillInfoService._summary_usable(self._mi(), LONG_SUMMARY + "……")[0])
        self.assertTrue(AIFillInfoService._summary_usable(self._mi(), LONG_SUMMARY + "...")[0])

    def test_ellipsis_short_fragment_still_rejected(self):
        # 剥掉省略号后仍过短的残片依旧拒绝（守卫意图不弱化）
        self.assertFalse(AIFillInfoService._summary_usable(self._mi(), "只有一句话的开头……")[0])
        self.assertFalse(AIFillInfoService._summary_usable(self._mi(), "…")[0])

    def test_placeholder_rejected(self):
        self.assertFalse(AIFillInfoService._summary_usable(self._mi(), "暂无简介，信息不足，无法确定这本书的内容")[0])

    def test_other_book_reference_rejected(self):
        summary = "《完全另一本书》讲述了" + "一个很长的故事。" * 20
        self.assertFalse(AIFillInfoService._summary_usable(self._mi(), summary)[0])

    def test_own_book_reference_allowed(self):
        summary = "《我是一具尸体》讲述了" + "一个很长的故事。" * 20
        self.assertTrue(AIFillInfoService._summary_usable(self._mi(), summary)[0])

    def test_shorter_than_existing_rejected(self):
        old = "原简介。" * 200
        self.assertFalse(AIFillInfoService._summary_usable(self._mi(old), LONG_SUMMARY)[0])

    def test_complete_summary_allowed(self):
        self.assertTrue(AIFillInfoService._summary_usable(self._mi(), LONG_SUMMARY)[0])
        # 原简介为空时，只检查新简介自身质量
        self.assertTrue(AIFillInfoService._summary_usable(self._mi(""), LONG_SUMMARY)[0])


class ApplyAiInfoTest(unittest.TestCase):
    def setUp(self):
        self.service = AIFillInfoService()

    def _apply(self, mi, info):
        db = FakeDB(mi)
        self.service.db = db
        ok, msg = self.service._apply_ai_info(1, info)
        return ok, msg, db

    def test_author_mismatch_blocks_write(self):
        mi = FakeMetadata(authors=["本书作者"], comments="原简介")
        info = AIBookInfo(category="小说", authors=["别人的作者"], summary=LONG_SUMMARY)
        ok, msg, db = self._apply(mi, info)
        self.assertFalse(ok)
        self.assertIn("作者不一致", msg)
        self.assertEqual(db.saved, [], "作者不一致时禁止任何写入")
        self.assertNotIn(AI_UPDATE_TAG, mi.tags)

    def test_successful_update_adds_ai_tag(self):
        mi = FakeMetadata(tags=["精校"])
        info = AIBookInfo(category="小说", tags=["网络小说"], authors=["本书作者"], summary=LONG_SUMMARY)
        ok, msg, db = self._apply(mi, info)
        self.assertTrue(ok, msg)
        self.assertEqual(len(db.saved), 1)
        self.assertIn(AI_UPDATE_TAG, mi.tags)
        self.assertIn("精校", mi.tags)
        self.assertIn("网络小说", mi.tags)
        # 重复更新不重复打标
        ok2, _, _ = self._apply(mi, info)
        self.assertTrue(ok2)
        self.assertEqual(mi.tags.count(AI_UPDATE_TAG), 1)

    def test_bad_summary_does_not_overwrite(self):
        original = "原简介。" * 100
        mi = FakeMetadata(comments=original)
        info = AIBookInfo(category="小说", authors=["本书作者"], summary="不完整的简介……")
        ok, msg, db = self._apply(mi, info)
        self.assertTrue(ok, msg)
        self.assertEqual(mi.comments, original, "不完整简介不得覆盖原简介")
        self.assertIn(AI_UPDATE_TAG, mi.tags)

    def test_chapter_mismatch_blocks_write(self):
        catalog = "\n".join("- 第%d章 标题" % i for i in range(1, 11))
        mi = FakeMetadata(catalog=catalog)
        info = AIBookInfo(
            category="小说",
            authors=["本书作者"],
            chapters=["第%d章 别的书" % i for i in range(1, 11)],
        )
        ok, msg, db = self._apply(mi, info)
        self.assertFalse(ok)
        self.assertIn("前十章", msg)
        self.assertEqual(db.saved, [])

    def test_chapter_match_allows_write(self):
        catalog = "\n".join("- 第%d章 标题" % i for i in range(1, 11))
        mi = FakeMetadata(catalog=catalog)
        info = AIBookInfo(
            category="小说",
            authors=["本书作者"],
            summary=LONG_SUMMARY,
            chapters=["第%d章 标题" % i for i in range(1, 11)],
        )
        ok, msg, db = self._apply(mi, info)
        self.assertTrue(ok, msg)
        self.assertEqual(len(db.saved), 1)

    def test_validate_error_blocks_write(self):
        class BrokenMetadata(FakeMetadata):
            def get(self, key, default=None):
                raise RuntimeError("custom column broken")

        mi = BrokenMetadata()
        info = AIBookInfo(category="小说", authors=["本书作者"], summary=LONG_SUMMARY)
        ok, msg, db = self._apply(mi, info)
        self.assertFalse(ok)
        self.assertEqual(db.saved, [])


class SkipLogicTest(unittest.TestCase):
    """批量跳过规则：带 AI待复核 / 信息完整且带 AI更新信息，均不搜索不调模型。"""

    def setUp(self):
        self.service = AIFillInfoService()

    def _mi(self, tags=None, authors=None, comments="", has_cover=True):
        mi = FakeMetadata(tags=tags, authors=authors, comments=comments)
        mi.has_cover = has_cover
        return mi

    def test_review_tag_skips(self):
        skip, reason = self.service._should_skip(self._mi(tags=[AI_REVIEW_TAG]))
        self.assertTrue(skip)
        self.assertIn("待复核", reason)

    def test_complete_updated_book_skips(self):
        mi = self._mi(tags=[AI_UPDATE_TAG], comments=LONG_SUMMARY)
        skip, _ = self.service._should_skip(mi)
        self.assertTrue(skip)

    def test_incomplete_updated_book_not_skipped(self):
        # 简介不完整 → 允许再次补全
        self.assertFalse(self.service._should_skip(self._mi(tags=[AI_UPDATE_TAG], comments="太短"))[0])
        # 无封面 → 不跳过
        mi = self._mi(tags=[AI_UPDATE_TAG], comments=LONG_SUMMARY, has_cover=False)
        self.assertFalse(self.service._should_skip(mi)[0])
        # 作者为占位名 → 不跳过
        mi = self._mi(tags=[AI_UPDATE_TAG], authors=["佚名"], comments=LONG_SUMMARY)
        self.assertFalse(self.service._should_skip(mi)[0])

    def test_untagged_book_not_skipped(self):
        self.assertFalse(self.service._should_skip(self._mi(comments=LONG_SUMMARY))[0])


class ReviewTagTest(unittest.TestCase):
    def setUp(self):
        self.service = AIFillInfoService()

    def test_mark_review_needed_appends_tag_only(self):
        mi = FakeMetadata(tags=["精校"], comments="原简介")
        db = FakeDB(mi)
        self.service.db = db
        self.assertTrue(self.service._mark_review_needed(1))
        self.assertIn(AI_REVIEW_TAG, mi.tags)
        self.assertIn("精校", mi.tags)
        self.assertEqual(mi.comments, "原简介", "打待复核标签不得改动其他字段")
        self.assertEqual(len(db.saved), 1)
        # 重复打标不重复写库
        self.service._mark_review_needed(1)
        self.assertEqual(mi.tags.count(AI_REVIEW_TAG), 1)
        self.assertEqual(len(db.saved), 1)

    def test_fill_one_marks_review_then_skips(self):
        mi = FakeMetadata(tags=[])
        db = FakeDB(mi)
        client = SimpleNamespace(
            last_reject_code=BookAIClient.REJECT_LOW_RELEVANCE,
            last_reject_reason="搜索参考与本书书名均不相关",
            get_book_info=lambda **kwargs: None,
        )
        # register_function 的 wrapper 会用新 AsyncService 的 db 调用 setup，
        # 这里把 setup 替换为注入 FakeDB
        with patch.object(self.service, "setup", lambda db, session: setattr(self.service, "db", db)), \
             patch.object(self.service, "_missing_api_key_msg", return_value=""), \
             patch.object(self.service, "_make_client", return_value=client), \
             patch("webserver.services.async_service.AsyncService") as mock_async:
            mock_async.return_value = SimpleNamespace(db=db, scoped_session=None)
            result = self.service.fill_one(1, force=True)
            self.assertEqual(result["status"], "fail")
            self.assertIn("待复核", result["msg"])
            self.assertIn(AI_REVIEW_TAG, mi.tags)
            # 之后批量（force=False）直接跳过，不再调用 client
            result2 = self.service.fill_one(1, force=False)
            self.assertEqual(result2["status"], "skip")
            self.assertIn("待复核", result2["msg"])


class TrailingVolumeTitleTest(unittest.TestCase):
    """分册书名（末尾数字）识别与基础书名回退刮削。"""

    def test_base_title_extraction(self):
        self.assertEqual(BookAIClient._base_title("大漠苍狼2"), "大漠苍狼")
        self.assertEqual(BookAIClient._base_title("沙海 3"), "沙海")
        self.assertEqual(BookAIClient._base_title("大唐双龙传3"), "大唐双龙传")
        # 年份/纯数字/乱码尾号不适用
        self.assertEqual(BookAIClient._base_title("超凡都市2035"), "")
        self.assertEqual(BookAIClient._base_title("1984"), "")
        self.assertEqual(BookAIClient._base_title("乱风1v1"), "")
        self.assertEqual(BookAIClient._base_title("丧尸不丧尸(改编加料版)01-90"), "")
        self.assertEqual(BookAIClient._base_title("大漠苍狼"), "")

    def test_low_relevance_with_base(self):
        books = [ref_book("大漠苍狼", ["南派三叔"])]
        # 不传 base：基础书名候选与《大漠苍狼2》无完整书名关系
        self.assertTrue(BookAIClient._references_low_relevance(books, "大漠苍狼2"))
        # 传 base：基础书名等值计入相关
        self.assertFalse(BookAIClient._references_low_relevance(books, "大漠苍狼2", base="大漠苍狼"))
        # 噪音候选仍不相关
        noise = [ref_book("战苍狼", ["南派三叔"])]
        self.assertTrue(BookAIClient._references_low_relevance(noise, "大漠苍狼2", base="大漠苍狼"))

    def test_author_conflict_with_base(self):
        books = [ref_book("大漠苍狼", ["别人"])]
        self.assertTrue(
            BookAIClient._references_author_conflict(books, "大漠苍狼2", ["南派三叔"], base="大漠苍狼")
        )

    def test_pick_references_ranks_base_match(self):
        books = [ref_book("战苍狼", ["南派三叔"]), ref_book("大漠苍狼", ["南派三叔"])]
        picked = BookAIClient._pick_references(books, "大漠苍狼2", authors=["南派三叔"], base="大漠苍狼")
        self.assertEqual(picked[0].title, "大漠苍狼")

    @patch("webserver.assistant.book_ai_client.BookSearch.search_books")
    def test_base_title_retry_on_low_relevance(self, mock_search):
        # 完整书名搜到的全是分词噪音 → 用基础书名补搜一次并合并
        mock_search.side_effect = [
            [ref_book("战苍狼", ["别人"])],
            [ref_book("大漠苍狼", ["南派三叔"])],
        ]
        client, calls = make_client()
        info = client.get_book_info("大漠苍狼2", ["南派三叔"], search_mode="fast")
        self.assertIsNotNone(info)
        self.assertEqual(mock_search.call_count, 2)
        self.assertEqual(mock_search.call_args_list[1].kwargs.get("title"), "大漠苍狼")
        self.assertEqual(len(calls), 1)



class LowRelevanceTest(unittest.TestCase):
    def test_all_irrelevant_detected(self):
        books = [ref_book("完全无关的书A", ["甲"]), ref_book("另一本无关书", ["乙"])]
        self.assertTrue(BookAIClient._references_low_relevance(books, "我是一具尸体"))

    def test_any_related_not_low(self):
        books = [ref_book("无关书", ["甲"]), ref_book("我是一具尸体", ["黑岩杨云"])]
        self.assertFalse(BookAIClient._references_low_relevance(books, "我是一具尸体"))

    def test_empty_search_not_low(self):
        self.assertFalse(BookAIClient._references_low_relevance([], "任何书名"))

    @patch("webserver.assistant.book_ai_client.BookSearch.search_books")
    def test_low_relevance_rejected_before_model(self, mock_search):
        mock_search.return_value = [ref_book("完全无关的书", ["甲"])]
        client, calls = make_client()
        info = client.get_book_info("我是一具尸体", ["杨云"], search_mode="fast")
        self.assertIsNone(info)
        self.assertEqual(len(calls), 0, "参考全部低相关时不得消耗模型 token")
        self.assertEqual(client.last_reject_code, BookAIClient.REJECT_LOW_RELEVANCE)


class ChapterPrecheckTest(unittest.TestCase):
    LOCAL = ["第1章：我的葬礼", "第2章：魂兮归来", "第3章：墓地鬼怪", "第4章：第一次吸血"]

    @patch("webserver.assistant.book_ai_client.BookSearch.get_book_catalog")
    @patch("webserver.assistant.book_ai_client.BookSearch.search_books")
    def test_remote_catalog_mismatch_rejected(self, mock_search, mock_catalog):
        mock_search.return_value = [ref_book("我是一具尸体", ["杨云"])]
        mock_catalog.return_value = ["第1章 别的书", "第2章 别的书", "第3章 别的书"]
        client, calls = make_client()
        info = client.get_book_info("我是一具尸体", ["杨云"], search_mode="fast", local_chapters=self.LOCAL)
        self.assertIsNone(info)
        self.assertEqual(len(calls), 0, "目录不一致时不得消耗模型 token")
        self.assertEqual(client.last_reject_code, BookAIClient.REJECT_CHAPTER_MISMATCH)

    @patch("webserver.assistant.book_ai_client.BookSearch.get_book_catalog")
    @patch("webserver.assistant.book_ai_client.BookSearch.search_books")
    def test_remote_catalog_match_fills_chapters(self, mock_search, mock_catalog):
        mock_search.return_value = [ref_book("我是一具尸体", ["杨云"])]
        mock_catalog.return_value = self.LOCAL
        client, calls = make_client()
        info = client.get_book_info("我是一具尸体", ["杨云"], search_mode="fast", local_chapters=self.LOCAL)
        self.assertIsNotNone(info)
        self.assertEqual(len(calls), 1)
        self.assertEqual(info.chapters, self.LOCAL, "信息源真实目录优先于模型输出")

    @patch("webserver.assistant.book_ai_client.BookSearch.get_book_catalog")
    @patch("webserver.assistant.book_ai_client.BookSearch.search_books")
    def test_no_local_chapters_uses_remote_for_fill(self, mock_search, mock_catalog):
        remote = ["第1章 xxx", "第2章 xxx", "第3章 xxx"]
        mock_search.return_value = [ref_book("我是一具尸体", ["杨云"])]
        mock_catalog.return_value = remote
        client, calls = make_client()
        info = client.get_book_info("我是一具尸体", ["杨云"], search_mode="fast")
        self.assertIsNotNone(info)
        self.assertEqual(len(calls), 1)
        self.assertEqual(info.chapters, remote, "本地无目录时用真实远程目录填充，供写库前校验")


class PluginCatalogTest(unittest.TestCase):
    def test_douban_get_catalog_parses_lines(self):
        from webserver.plugins.meta.douban.plugin import DoubanMetaPlugin
        book = SimpleNamespace(catalog="第一章 开始\n第二章 发展\n\n第三章 高潮")
        self.assertEqual(DoubanMetaPlugin().get_catalog(book), ["第一章 开始", "第二章 发展", "第三章 高潮"])
        self.assertEqual(DoubanMetaPlugin().get_catalog(SimpleNamespace(catalog="")), [])

    @patch("webserver.plugins.meta.ujxsw.api.requests.get")
    def test_ujxsw_fetch_catalog(self, mock_get):
        from webserver.plugins.meta.ujxsw import api
        rows = "".join(
            '<a href="/read/162/%d.html">第%d章：标题%d</a>' % (1000 + i, i, i) for i in range(1, 15)
        )
        html = '<html><body><a href="/book/162/">返回封面</a>%s</body></html>' % rows
        mock_get.return_value = SimpleNamespace(
            text=html, apparent_encoding="utf-8", raise_for_status=lambda: None
        )
        chapters = api.fetch_catalog("http://wap.ujxsw.org/book/162/", limit=10)
        self.assertEqual(len(chapters), 10)
        self.assertEqual(chapters[0], "第1章：标题1")
        self.assertEqual(chapters[9], "第10章：标题10")
        # 无法识别书籍 id 的地址直接返回空
        self.assertEqual(api.fetch_catalog(""), [])

    def test_book_search_routes_catalog_by_provider(self):
        from webserver.services.book_search import BookSearch
        # 无 provider_key → 空；未知 provider → 空（不抛异常）
        self.assertEqual(BookSearch.get_book_catalog(SimpleNamespace()), [])
        self.assertEqual(BookSearch.get_book_catalog(SimpleNamespace(provider_key="不存在")), [])
        # 豆瓣 provider 走插件解析
        book = SimpleNamespace(provider_key="douban", catalog="第一章 A\n第二章 B")
        self.assertEqual(BookSearch.get_book_catalog(book), ["第一章 A", "第二章 B"])


class BatchFlowTest(unittest.TestCase):
    """批量端到端：已更新完整的跳过、低相关的打待复核、正常的更新；第二轮全部跳过零搜索。"""

    def test_batch_skip_review_and_second_round(self):
        mi_done = FakeMetadata(title="已更新书", tags=[AI_UPDATE_TAG], comments=LONG_SUMMARY)
        mi_done.has_cover = True
        mi_review = FakeMetadata(title="低相关书", authors=["杨云"], tags=[])
        mi_review.has_cover = True
        mi_ok = FakeMetadata(title="正常书", tags=[], comments="")
        mi_ok.has_cover = True
        books = {1: mi_done, 2: mi_review, 3: mi_ok}
        saved = []

        class MultiDB:
            new_api = SimpleNamespace(set_field=lambda *a, **k: None)

            def get_metadata(self, book_id, index_is_id=True):
                return books[book_id]

            def set_metadata(self, book_id, mi, **kwargs):
                saved.append(book_id)

            def set_cover(self, book_id, data):
                pass

        class FakeAIClient:
            def __init__(self):
                self.last_reject_code = ""
                self.last_reject_reason = ""
                self.calls = []

            def get_book_info(self, title, authors, **kwargs):
                self.calls.append(title)
                self.last_reject_code = ""
                self.last_reject_reason = ""
                if title == "低相关书":
                    self.last_reject_code = BookAIClient.REJECT_LOW_RELEVANCE
                    self.last_reject_reason = "搜索参考与本书书名均不相关"
                    return None
                return AIBookInfo(category="小说", authors=list(authors), summary=LONG_SUMMARY)

        service = AIFillInfoService()
        service.db = MultiDB()
        client = FakeAIClient()
        conf = {"AI_ENABLED": True, "AI_ALLOW_SET_CATEGORY": True, "DEFAULT_LANGUAGE": "zho"}
        with patch.object(service, "_missing_api_key_msg", return_value=""), \
             patch.object(service, "_make_client", return_value=client), \
             patch.object(service, "_module_disabled", return_value=False), \
             patch("webserver.services.ai_fillinfo.CONF", conf), \
             patch("webserver.services.ai_fillinfo.BackgroundService") as mock_bg:
            mock_bg.return_value.update_task.return_value = SimpleNamespace(id=99)
            service._run_fill_all([1, 2, 3])
            # 第一轮：已更新书跳过（未发起搜索）；低相关书打待复核；正常书更新成功
            self.assertEqual(client.calls, ["低相关书", "正常书"])
            self.assertEqual(service.count_skip, 1)
            self.assertEqual(service.count_done, 1)
            self.assertEqual(service.count_fail, 1)
            self.assertIn(AI_REVIEW_TAG, mi_review.tags)
            self.assertIn(AI_UPDATE_TAG, mi_ok.tags)
            self.assertEqual(mi_review.comments, "", "待复核书不得被改动简介")

            # 第二轮：三本全部跳过（待复核 + 两本信息完整且已更新），零搜索零 token
            client.calls = []
            service._run_fill_all([1, 2, 3])
            self.assertEqual(client.calls, [], "第二轮不得再发起任何搜索/模型调用")
            self.assertEqual(service.count_skip, 3)
            self.assertEqual(service.count_done, 0)


if __name__ == "__main__":
    unittest.main()
