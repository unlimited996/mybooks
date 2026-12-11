#!/usr/bin/env python3
# -*- coding: UTF-8 -*-

import codecs
import os
import tempfile
import unittest
from unittest import mock

from webserver.plugins.parser import txt as txt_module
from webserver.plugins.parser.txt import (
    TxtParser,
    decode_text_bytes,
    decode_txt_slice,
    get_file_encoding,
)


testdir = os.path.dirname(os.path.realpath(__file__))


class TestTxtParse(unittest.TestCase):
    BOOK_PATH = testdir + "/cases/book.txt"
    BOOK_ENCODING = "gb18030"
    BOOK_TOC = [
            {
                "id": 1,
                "title": "《秦吏》",
                "start": 12,
                "end": 32
                },
            {
                "id": 2,
                "title": "简介：",
                "start": 40,
                "end": 544
                },
            {
                "id": 3,
                "title": "第一卷 小亭长",
                "start": 559,
                "end": 563
                },
            {
                "id": 4,
                "title": "第0001章 士伍，请出示身份证！",
                "start": 594,
                "end": 6565
                },
            {
                "id": 5,
                "title": "第0002章 天下事与眼前事",
                "start": 6590,
                "end": -1
                }
            ]

    def test_get_file_encoding(self):
        encoding = get_file_encoding(self.BOOK_PATH)
        self.assertEqual(encoding, self.BOOK_ENCODING)

    def test_parse_text_book_table_of_content(self):
        with open(self.BOOK_PATH, "rb") as fileobj:
            raw = fileobj.read()
        toc = TxtParser().parse_txt_book_toc(raw, self.BOOK_ENCODING)
        self.assertEqual(toc, self.BOOK_TOC)

    def test_parse(self):
        meta = TxtParser().parse(self.BOOK_PATH)
        self.assertEqual(meta['encoding'], self.BOOK_ENCODING)
        self.assertEqual(meta['version'], txt_module.TXT_PARSER_VERSION)
        self.assertEqual(meta['toc'], self.BOOK_TOC)

    def test_utf8_is_not_misdetected_as_single_byte_encoding(self):
        raw = "第1章 正文\n品武器：紫竹棍".encode("utf-8")
        with mock.patch.object(txt_module, "get_content_encoding", return_value="cp720"):
            text, encoding = decode_text_bytes(raw)
            self.assertEqual((text, encoding), (raw.decode("utf-8"), "utf-8"))

            fd, path = tempfile.mkstemp(suffix=".txt")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(raw)
                self.assertEqual(get_file_encoding(path), "utf-8")
            finally:
                os.remove(path)

    def test_gb18030_and_utf8_bom(self):
        text, encoding = decode_text_bytes("第一章 起\n正文".encode("gb18030"))
        self.assertEqual((text, encoding), ("第一章 起\n正文", "gb18030"))

        text, encoding = decode_text_bytes(codecs.BOM_UTF8 + "第一章 起".encode("utf-8"))
        self.assertEqual((text, encoding), ("第一章 起", "utf-8-sig"))

    def test_decode_txt_slice_trims_split_multibyte_edges(self):
        raw = "正文内容".encode("utf-8")
        self.assertEqual(decode_txt_slice(raw[1:-1], "utf-8"), "文内")
        self.assertEqual(decode_txt_slice("紫竹棍".encode("utf-8"), "utf-8"), "紫竹棍")

    def test_colon_status_lines_are_not_chapters(self):
        raw = "灵气：48（48）\n灵气：48\n标题(12)\n普通正文内容。\n标题124\n".encode("utf-8")
        toc = TxtParser().parse_txt_book_toc(raw, "utf-8")
        self.assertEqual([item["title"] for item in toc], ["标题(12)", "标题124"])

    def test_parse_txt_book_toc_yields_gil(self):
        """长解析必须定期让出 GIL：整本扫描一直占着会把同进程的 IOLoop 饿住数秒"""

        class TimeStub(object):
            def __init__(self):
                self.sleeps = []

            def sleep(self, seconds):
                self.sleeps.append(seconds)

        stub = TimeStub()
        chapters = 500
        body = "".join("第%04d章 测试章节\n这是一段普通正文。\n" % i for i in range(1, chapters + 1))
        with mock.patch.object(txt_module, "time", stub):
            toc = TxtParser().parse_txt_book_toc(body.encode("utf-8"), "utf-8")

        self.assertEqual(len(toc), chapters)
        # 每章两行，每扫 GIL_YIELD_EVERY_LINES 行让出一次
        expected = chapters * 2 // txt_module.GIL_YIELD_EVERY_LINES
        self.assertEqual(stub.sleeps, [0] * expected)

