#!/usr/bin/env python3
# -*- coding: UTF-8 -*-

import codecs
import json
import logging
import re
import time

# 整本扫描是纯 Python 循环，几十万行的解析若一直占着 GIL，会把同进程里的
# Tornado IOLoop 饿住（实测接口延迟从 5ms 恶化到数秒）。正常路径由
# ExtractService 放到独立子进程里跑，这里定期让出只是给进程内调用兜底。
GIL_YIELD_EVERY_LINES = 200

#: 解析结果格式版本：v2 起改为「整本可靠编码检测 + 原始字节行偏移」。
#: 旧版用 100 字节 chardet 猜编码 + 文本模式 tell() 记偏移，会产生错误编码
#: 与错位偏移（阅读器按它 seek 会切在多字节字符中间）；旧版 content.json
#: 索引由 load_txt_content_index 按版本号自动失效重建。
TXT_PARSER_VERSION = 2

# 编码检测只需要样本，整本读进来再交给 chardet 会白白多占一份内存；
# 64KB 足够区分 UTF-8/GB 系（旧版只读 100 字节，中文样本太小极易误判）。
ENCODING_SAMPLE_BYTES = 64 * 1024

# BOM 判断顺序要从长到短：UTF-32 LE 的前两字节和 UTF-16 LE 相同
_TEXT_BOMS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)

# chardet 归一后只信这些编码：cp720/latin-1/windows-125x 等单字节编码
# 对任何字节都能"解码成功"，小样本中文 UTF-8 常被误判成它们（实测《垂钓之神》
# 的阅读切片被判成 cp720 导致整段乱码），必须排除。
_TRUSTED_ENCODINGS = ("utf-8", "utf-8-sig", "gb18030", "big5", "utf-16", "utf-32")


def get_content_encoding(byte):
    import chardet
    return chardet.detect(byte)['encoding'] or 'GB2312'


def _normalize_encoding(name):
    """把 chardet 的各种写法收敛到 Python 能稳定解码的几种。"""
    n = (name or "").strip().lower().replace("_", "-")
    if not n:
        return ""
    if "gb" in n or n in ("hz-gb-2312", "euc-cn", "cp936"):
        return "gb18030"
    if "big5" in n or "cp950" in n:
        return "big5"
    if "utf-16" in n or n == "utf16":
        return "utf-16"
    if "utf-32" in n or n == "utf32":
        return "utf-32"
    if "utf-8" in n or n == "utf8":
        return "utf-8"
    return n


def _trusted_chardet_encoding(sample):
    """chardet 猜测归一化 + 白名单过滤；不可信时返回空串。"""
    enc = _normalize_encoding(get_content_encoding(sample))
    return enc if enc in _TRUSTED_ENCODINGS else ""


def _sample_decodes(sample, enc):
    """样本能否按 enc 解码；样本末尾切断多字节字符不算失败。"""
    try:
        sample.decode(enc)
        return True
    except UnicodeDecodeError as e:
        return e.start >= len(sample) - 4
    except LookupError:
        return False


def get_file_encoding(file):
    """文件编码的可靠检测：BOM → 样本严格 UTF-8 → chardet 白名单 → gb18030/big5。

    供阅读接口等「只要编码、不整本解码」的场景使用；目录解析/排版等整本场景
    用 decode_text_bytes（整本严格试解，更可靠）。
    """
    with open(file, 'rb') as f:
        sample = f.read(ENCODING_SAMPLE_BYTES)
    for bom, enc in _TEXT_BOMS:
        if sample.startswith(bom):
            return enc
    candidates = ["utf-8"]
    detected = _trusted_chardet_encoding(sample)
    if detected and detected not in candidates:
        candidates.append(detected)
    for enc in ("gb18030", "big5"):
        if enc not in candidates:
            candidates.append(enc)
    for enc in candidates:
        if _sample_decodes(sample, enc):
            return enc
    return "utf-8"


def decode_text_bytes(raw):
    """把 TXT 字节解码成 Unicode，返回 (text, encoding)。

    与小说排版功能共用同一套算法：BOM → 严格 UTF-8 → chardet 白名单 →
    常见中文编码逐个整本严格试解；全部失败时才按替换字符最少的方案容错。
    UTF-8 永远优先于 chardet 猜测——单字节编码（cp720 等）对任何字节都能
    "严格解码成功"，若排在前面会把正常 UTF-8 中文解成乱码。
    """
    for bom, enc in _TEXT_BOMS:
        if raw.startswith(bom):
            text = raw.decode(enc, errors="replace").lstrip("\ufeff")
            return text, enc

    sample = raw[:ENCODING_SAMPLE_BYTES]
    candidates = ["utf-8"]
    detected = _trusted_chardet_encoding(sample)
    if detected and detected not in candidates:
        candidates.append(detected)
    for enc in ("gb18030", "big5"):
        if enc not in candidates:
            candidates.append(enc)

    for enc in candidates:
        try:
            return raw.decode(enc), enc
        except (LookupError, UnicodeDecodeError):
            continue

    best = None
    for enc in candidates:
        text = raw.decode(enc, errors="replace")
        bad = text.count("\ufffd")
        if best is None or bad < best[0]:
            best = (bad, text, enc)
    return best[1], best[2]


def decode_txt_slice(content, encoding):
    """按统一编码解码阅读器切片，返回正常文本。

    - 编码必须来自目录索引或整本/大样本检测，不能对切片单独 chardet；
    - errors='replace' 而非旧版 ignore：非法字节显示为替换符而不是悄悄丢字；
    - start/end 若切在多字节字符中间，首尾会产生替换符，去掉它们，
    正文行内数据完整，不受影响。
    """
    text = content.decode(encoding=encoding or "utf-8", errors="replace")
    return text.strip("\ufeff\ufffd")


# 与 calibre.utils.wordcount 一致的“字数”口径：ord > 0x3000 的字符逐字计，
# 其余按空白分词。用于 EPUB/TXT 共用，避免两种格式给出不同口径的数字。
ASIAN_CHARS_RE = re.compile(r'[^\u0000-\u3000]')


def count_words(text):
    asian = len(ASIAN_CHARS_RE.findall(text))
    non_asian = ASIAN_CHARS_RE.sub(' ', text)
    return asian + len(non_asian.split())


class TxtParser:
    # 目录解析规则
    TXT_CONTENT_RULES = [
        {
            "name": "目录(去空白)",
            "example": "第一章 假装第一章前面有空白但我不要",
            "rule": r"(?=[　\s])(?:序章|楔子|正文(?!完|结)|终章|后记|尾声|番外|第\s{0,4}[\d〇零一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟]+?\s{0,4}(?:章|节(?!课)|卷|集(?![合和]))).{0,30}$"}, # noqa
        {
            "name": "目录",
            "example": "第一章 标准的粤语就是这样",
            "rule": r"^[ 　\t]{0,4}(?:序章|序言|楔子|正文(?!完|结)|终章|后记|尾声|番外|第\s{0,4}[\d〇零一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟]+?\s{0,4}(?:章|节(?!课)|卷|集(?![合和])|部(?![分赛游])|篇(?!张))).{0,30}$"}, # noqa
        {
            "name": "数字 分隔符 标题名称",
            "example": "1、这个就是标题",
            "rule": r"^[ 　\t]{0,4}\d{1,5}[:：,.， 、_—\-].{1,30}$"},
        {
            "name": "大写数字 分隔符 标题名称",
            "example": "一、只有前面的数字有差别\n二十四章 我瞎编的标题",
            "rule": r"^[ 　\t]{0,4}(?:序章|楔子|正文(?!完|结)|终章|后记|尾声|番外|[零一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟]{1,8}章?)[ 、_—\-].{1,30}$"},
        {
            "name": "正文 标题/序号",
            "example": "正文 我乃常山赵子龙",
            "rule": r"^[ 　\t]{0,4}正文[ 　]{1,4}.{0,20}$"},
        {
            "name": "Chapter/Section/Part/Episode 序号 标题",
            "example": "Chapter 1 MyGrandmaIsNB",
            "rule": r"^[ 　\t]{0,4}(?:[Cc]hapter|[Ss]ection|[Pp]art|ＰＡＲＴ|[Nn][oO][.、]|[Ee]pisode|(?:内容|文章)?简介|文案|前言|序章|楔子|正文(?!完|结)|终章|后记|尾声|番外)\s{0,4}\d{1,4}.{0,30}$"}, # noqa
        {
            "name": "特殊符号 序号 标题",
            "example": "【第一章 后面的符号可以没有",
            "rule": r"(?=[\s　])[【〔〖「『〈［\[](?:第|[Cc]hapter)[\d零一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟]{1,10}[章节].{0,20}$"},
        {
            "name": "特殊符号 标题(成对)",
            "example": "『加个直角引号更专业』\n(11)我奶常山赵子聋",
            "rule": r"^(?=[\s　]{0,4})(?:[\[〈「『〖〔《（【\(].{1,30}[\)】）》〕〗』」〉\]]?|(?:内容|文章)?简介|文案|前言|序章|楔子|正文(?!完|结)|终章|后记|尾声|番外)[ 　]{0,4}$"}, # noqa
        {
            "name": "特殊符号 标题(单个)",
            "example": "☆、晋江作者最喜欢的格式",
            "rule": r"^(?=[\s　]{0,4})(?:[☆★✦✧].{1,30}|(?:内容|文章)?简介|文案|前言|序章|楔子|正文(?!完|结)|终章|后记|尾声|番外)[ 　]{0,4}$"},
        {
            "name": "章/卷 序号 标题",
            "example": "卷五 开源盛世",
            "rule": r"^[ \t　]{0,4}(?:(?:内容|文章)?简介|文案|前言|序章|楔子|正文(?!完|结)|终章|后记|尾声|番外|[卷章][\d零一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟]{1,8})[ 　]{0,4}.{0,30}$"}, # noqa
        {
            # 含冒号的「标题+括号数字」是小说状态/属性行（如「灵气：48（48）」），
            # 不是章节——旧规则把它们收进目录，真章节被切成碎片
            "name": "书名 括号 序号",
            "example": "标题后面数字有括号(12)",
            "rule": r"^[^：:]{1,20}[(（][\d〇零一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟]{1,8}[)）][ 　\\t]{0,4}$"},
        {
            # 同上：含冒号的「标题+数字」按状态行排除（如「灵气：48」）
            "name": "书名 序号",
            "example": "标题后面数字没有括号124",
            "rule": r"^[^：:]{1,20}[\d〇零一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟]{1,8}[ 　\\t]{0,4}$"},
        {
            "name": "字数分割 分节阅读",
            "example": "分节|分页|分段阅读\n第一页",
            "rule": r"(?=[ 　\t]{0,4})(?:.{0,15}分[页节章段]阅读[-_ ]|第\s{0,4}[\d零一二两三四五六七八九十百千万]{1,6}\s{0,4}[页节]).{0,30}$"
        }
    ]

    def parse(self, filepath):
        with open(filepath, 'rb') as f:
            raw = f.read()
        # 整本严格试解确定编码：UTF-8 中文书不会再被小样本 chardet 带偏
        _, encoding = decode_text_bytes(raw)
        logging.info("encoding is [%s] from file [%s]", encoding, filepath)
        toc = self.parse_txt_book_toc(raw, encoding)
        return {"encoding": encoding, "toc": toc, "version": TXT_PARSER_VERSION}

    def count_file(self, filepath):
        """只统计整本字数，不做目录正则扫描；供独立字数统计使用。"""
        with open(filepath, 'rb') as f:
            raw = f.read()
        text, encoding = decode_text_bytes(raw)
        total = 0
        scanned = 0
        for line in text.split("\n"):
            total += count_words(line)
            scanned += 1
            if scanned % GIL_YIELD_EVERY_LINES == 0:
                time.sleep(0)
        return {"encoding": encoding, "word_count": total}

    def parse_txt_book_toc(self, raw, encoding):
        """在原始字节上按行扫描章节标题，start/end 为真实字节偏移。

        旧版在文本文件对象上 readline()+tell()：编码误判时 errors='ignore'
        会丢字节，文本模式 tell() 返回的 cookie 与阅读接口 rb seek 的字节
        偏移对不上，切片因此切在多字节字符中间。这里按 b'\\n' 分字节行、
        偏移纯字节累计，与 TxtRead 的 rb seek/read 严格对齐；
        每行用整本统一编码解码（单行 replace 容错），章节正则不受影响。
        """
        toc = []
        idx = 1
        pre_chapter = None
        pre_seek = -1

        position = 0  # 当前行起始的真实字节偏移
        scanned = 0
        for raw_line in raw.split(b"\n"):
            line = raw_line.decode(encoding, errors="replace").rstrip("\r")
            position += len(raw_line) + 1  # 含 '\n'，即「当前行之后」的偏移
            # 与旧实现 tell() 同语义：章节 start 是标题行之后（正文起点），
            # end 是下一章标题行的起始（pre_seek 为上一行的行后偏移）
            seek_position = position
            for rule in self.TXT_CONTENT_RULES:
                try:
                    matches = re.findall(rule['rule'], line)
                except Exception as e:
                    logging.error("re.findall fail: err=%s, rule=%s", e, rule['rule'])
                    continue

                if len(matches) == 0:
                    continue

                if pre_chapter is not None:
                    # 此时引用的对象还是上一个章节的，设置结尾位置
                    pre_chapter["end"] = pre_seek

                pre_chapter = {
                    "id": idx,
                    "title": matches[0].strip(),
                    "start": seek_position,
                    "end": -1
                }
                toc.append(pre_chapter)
                idx += 1
                break
            pre_seek = seek_position
            scanned += 1
            if scanned % GIL_YIELD_EVERY_LINES == 0:
                time.sleep(0)
        if len(toc) == 0:
            toc = [{
                "id": 1,
                "title": "全部",
                "start": 0,
                "end": -1
            }]
        return toc


if __name__ == '__main__':
    import sys

    if len(sys.argv) == 1:
        print("%s FILE.TXT" % sys.argv[0])
    elif len(sys.argv) >= 3 and sys.argv[1] == '--count':
        result = TxtParser().count_file(sys.argv[2])
        print(json.dumps(result, ensure_ascii=False))
    else:
        toc = TxtParser().parse(sys.argv[1])
        print(json.dumps(toc, ensure_ascii=False, indent=2))
