import tests as _test_environment  # noqa: F401

import unittest

from ysupport.retrieval.docs_repo_tools import (
    _docs_query_specs,
    _should_include_flex_docs,
)


class DocsRepoToolsTests(unittest.TestCase):
    def test_should_include_flex_docs_routing(self) -> None:
        self.assertTrue(_should_include_flex_docs("what is flex?"))
        self.assertTrue(_should_include_flex_docs("how do troves get redeemed?"))
        self.assertTrue(_should_include_flex_docs("what is a lender vault?"))
        self.assertTrue(_should_include_flex_docs("how is this different from liquity?"))
        self.assertFalse(_should_include_flex_docs("what does redeem mean in yearn?"))

    def test_docs_query_specs_include_yips_from_yearn_docs(self) -> None:
        self.assertEqual(
            _docs_query_specs(
                ["yearn-docs", "flex-docs"], include_yips=True
            ),
            [
                ("yearn-docs", "documentation"),
                ("yearn-docs", "yip"),
                ("flex-docs", "documentation"),
            ],
        )
