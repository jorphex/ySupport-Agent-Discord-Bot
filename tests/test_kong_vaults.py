import unittest

from ysupport.tools import yearn_targets


class KongAddressIndexTests(unittest.TestCase):
    def test_index_preserves_vault_strategy_and_staking_relationships(self) -> None:
        vault = "0x1111111111111111111111111111111111111111"
        strategy = "0x2222222222222222222222222222222222222222"
        staking = "0x3333333333333333333333333333333333333333"
        index = yearn_targets._build_kong_address_index(
            {
                "vaults": [
                    {
                        "chainId": 1,
                        "address": vault,
                        "name": "USDC yVault",
                        "symbol": "yvUSDC",
                        "strategies": [strategy],
                        "staking": {
                            "available": True,
                            "address": staking,
                            "source": "VeYFI",
                        },
                    }
                ],
                "strategies": [
                    {
                        "chainId": 1,
                        "address": strategy,
                        "name": "USDC Lender",
                    }
                ],
            }
        )

        self.assertEqual(index[vault][0]["kind"], "vault")
        self.assertEqual(index[strategy][0]["kind"], "strategy")
        self.assertEqual(index[strategy][0]["vault_address"], vault)
        self.assertEqual(index[staking][0]["kind"], "wrapper_or_gauge")

    def test_canonical_vault_wins_over_nested_strategy_relationships(self) -> None:
        address = "0x1111111111111111111111111111111111111111"
        selected = yearn_targets._select_yearn_address_entry(
            [
                {
                    "kind": "strategy",
                    "chain": "ethereum",
                    "vault_address": "0x2222222222222222222222222222222222222222",
                },
                {
                    "kind": "vault",
                    "chain": "ethereum",
                    "vault_address": address,
                },
                {
                    "kind": "strategy",
                    "chain": "ethereum",
                    "vault_address": "0x3333333333333333333333333333333333333333",
                },
            ],
            chain_hint="ethereum",
        )

        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertEqual(selected["kind"], "vault")
        self.assertEqual(selected["vault_address"], address)

    def test_index_ignores_strategy_for_non_yearn_vault(self) -> None:
        strategy = "0x2222222222222222222222222222222222222222"
        index = yearn_targets._build_kong_address_index(
            {
                "vaults": [],
                "strategies": [
                    {
                        "chainId": 1,
                        "address": strategy,
                        "name": "External Strategy",
                    }
                ],
            }
        )

        self.assertNotIn(strategy, index)
