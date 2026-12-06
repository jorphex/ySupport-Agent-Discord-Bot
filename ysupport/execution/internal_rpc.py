"""Private per-turn RPC access; the command-line client imports only stdlib.

The bot owns providers and executes existing read helpers. Native subprocesses
receive only this client's command and a temporary Unix socket path, never RPC
credentials. This is independent of the MCP server.
"""

import argparse
import asyncio
import inspect
import json
import os
from pathlib import Path
import re
import socket
import sys
from uuid import uuid4


class InternalRpcServer:
    MAX_OPERATIONS = 8
    MAX_RPC_CALLS = 4096
    MAX_PACKET_BYTES = 32768
    MAX_RESULT_CHARS = 60000
    MAX_CLIENTS = 4
    OPERATIONS = {
        "inspect_onchain": {
            "required": ["chain", "mode"],
            "modes": ["call", "receipt", "logs", "tx_summary", "tx_investigate"],
            "optional": ["tx_hash", "to_address", "function_signature", "args_json", "output_types_json", "function_abi_json", "address", "topics_json", "from_block", "to_block", "event_abis_json", "block_identifier", "max_results"],
        },
        "check_all_deposits": {
            "required": ["user_address_or_ens"], "optional": ["token_symbol", "chain"],
            "description": "Scan wallet and gauge share balances, including older Yearn vaults. Use known chain and token/receipt-symbol filters; broad scans consume more RPC calls. For a known vault, prefer targeted reads or get_withdrawal_instructions. Balances do not establish recovery/distribution rights; use authoritative process documentation for those.",
        },
        "get_withdrawal_instructions": {
            "required": ["vault_address", "chain"],
            "optional": ["user_address_or_ens", "shares_raw", "receiver_address"],
            "description": "For an exact V3 redemption, pass shares_raw as a positive integer in raw share units and receiver_address as the requested recipient. Omit shares_raw for maximum redeemable shares and receiver_address for the owner. Do not guess amounts or recipients.",
        },
        "read_contracts": {
            "required": ["chain", "calls_json"],
            "optional": ["block_identifier", "tx_hash"],
            "description": "Batch up to eight relevant contract reads at one block. Use tx_hash for historical transaction-block observations; current balances cannot diagnose an old failure. Each query uses inspect_onchain call fields, excluding chain/mode/block. Partial failures remain explicit.",
        },
        "get_wallet_history": {
            "required": ["chain", "wallet_address", "token_address"],
            "optional": ["tx_hashes_json", "from_block", "to_block", "max_results", "verify_payout"],
            "description": "Verify wallet-specific ERC20 transfers/burns from supplied transaction hashes (max five), a bounded block range (max 5000), or recent Kong transfer candidates. Coverage is scoped; absent recent transfers are not complete history or proof of an unpaid claim. Use for migration/retired receipts before inferring economic value or operator action. Set verify_payout=true only when confirming a withdrawal payout.",
        },
        "read_chain_state": {
            "required": ["chain", "method", "params_json"], "optional": [],
            "description": "Basic native balance, nonce, fee, block, code and storage reads. params_json is a JSON array of RPC parameters. Use specialised helpers for decoded transactions, contract calls, logs and wallet position scans.",
        },
    }

    def __init__(self, run_dir, *, timeout_seconds=300):
        self.run_dir = Path(run_dir)
        self.socket_path = self.run_dir / "internal_rpc.sock"
        self.timeout_seconds = timeout_seconds
        self.operation_count = 0
        self.reads = []
        self.verified_evidence = {}
        self.evidence_scopes = set()
        self.tasks = set()
        self.lock = asyncio.Lock()
        self.server = None
        self.budget = None

    async def __aenter__(self):
        from ysupport.tools.chain_access import RpcReadBudget

        self.budget = RpcReadBudget(max_calls=self.MAX_RPC_CALLS, timeout_seconds=self.timeout_seconds)
        self.server = await asyncio.start_unix_server(self._handle, path=self.socket_path, limit=self.MAX_PACKET_BYTES)
        self.socket_path.chmod(0o600)
        return self

    async def __aexit__(self, *_args):
        await self.close()

    @property
    def description(self):
        return {
            "command": [sys.executable, "-B", str(Path(__file__).resolve()), str(self.socket_path)],
            "input": "Send one JSON object on stdin: {operation: name, arguments: object}.",
            "operations": {**self.OPERATIONS, "read_chain_state": {
                **self.OPERATIONS["read_chain_state"], "methods": sorted(self.budget.DIRECT_READ_METHODS),
            }},
            "limits": {"operations": self.MAX_OPERATIONS, "rpc_calls": self.MAX_RPC_CALLS, "log_blocks": 5000},
        }

    async def close(self):
        if self.budget is not None:
            self.budget.close()
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        active = list(self.tasks)
        for task in active:
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        self.socket_path.unlink(missing_ok=True)
        if self.budget is not None:
            (self.run_dir / "internal_rpc_usage.json").write_text(json.dumps({
                "operations": self.operation_count, "rpc_calls": self.budget.used,
                "reads": self.reads,
                "budget_exhausted": self.budget.exhausted,
            }))

    async def _handle(self, reader, writer):
        if len(self.tasks) >= self.MAX_CLIENTS:
            writer.transport.abort()
            return
        task = asyncio.current_task()
        self.tasks.add(task)
        try:
            reply = await self._reply(reader)
            writer.write((json.dumps(reply) + "\n").encode())
            await asyncio.wait_for(writer.drain(), timeout=5)
        except (ConnectionError, asyncio.TimeoutError):
            pass
        finally:
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=1)
            except (ConnectionError, asyncio.TimeoutError):
                writer.transport.abort()
            except asyncio.CancelledError:
                writer.transport.abort()
                raise
            finally:
                self.tasks.discard(task)

    async def _reply(self, reader):
        try:
            packet = await asyncio.wait_for(reader.readline(), timeout=5)
            query = json.loads(packet)
            async with self.lock:
                if reader.at_eof():
                    raise ValueError("Internal read caller disconnected.")
                if self.operation_count >= self.MAX_OPERATIONS:
                    raise ValueError("Internal operation limit reached.")
                self.operation_count += 1
                execution = asyncio.create_task(self._execute(query))
                disconnected = asyncio.create_task(reader.read(1))
                try:
                    done, _ = await asyncio.wait({execution, disconnected}, return_when=asyncio.FIRST_COMPLETED)
                    if disconnected in done and not execution.done():
                        self.budget.close()
                        raise ValueError("Internal read caller disconnected; observation is incomplete.")
                    result = await execution
                finally:
                    for pending in (execution, disconnected):
                        if not pending.done():
                            pending.cancel()
                    await asyncio.gather(execution, disconnected, return_exceptions=True)
            reply = {"ok": True, "result": result, "rpc_calls": self.budget.used, "budget_exhausted": self.budget.exhausted}
            if query["operation"] in {"get_wallet_history", "get_withdrawal_instructions"} and result.startswith("{"):
                from ysupport.execution.verified_evidence import evidence_from_read

                try:
                    data = json.loads(result)
                    proofs = evidence_from_read(query["operation"], query["arguments"]["chain"].strip().lower(), data)
                    if data.get("kind") == "v3_protected_redemption":
                        self.evidence_scopes.add("redemption")
                        if not data.get("wallet"):
                            self.evidence_scopes.add("redemption_needs_wallet")
                except (ValueError, TypeError, KeyError):
                    proofs = []
                if proofs:
                    reply["evidence"] = []
                    for proof in proofs:
                        ref = uuid4().hex
                        self.verified_evidence[ref] = proof
                        reply["evidence"].append({"ref": ref, "kind": proof.kind, "summary": proof.summary})
        except (ValueError, TypeError) as exc:
            reply = {"ok": False, "error": self._redact(str(exc))[:500]}
        except asyncio.TimeoutError:
            self.budget.close()
            reply = {"ok": False, "error": "Internal RPC timed out; observation is incomplete."}
        except Exception:
            reply = {"ok": False, "error": "Internal RPC read failed; observation is incomplete."}
        return reply

    async def _execute(self, query):
        from ysupport import config
        from ysupport.tools import chain_access

        if not isinstance(query, dict) or set(query) != {"operation", "arguments"}:
            raise ValueError("Expected operation and arguments only.")
        operation, args = query["operation"], query["arguments"]
        if not isinstance(operation, str) or operation not in self.OPERATIONS or not isinstance(args, dict):
            raise ValueError("Unknown internal read operation or invalid arguments.")
        args = dict(args)
        for name in ("chain", "mode"):
            if name in args:
                if not isinstance(args[name], str):
                    raise ValueError("Internal chain and mode must be names.")
                args[name] = args[name].strip().lower()
        if operation == "get_withdrawal_instructions":
            args.setdefault("user_address_or_ens", None)
        schema = self.OPERATIONS[operation]
        if set(args) - set(schema["required"] + schema["optional"]):
            raise ValueError("Unsupported internal read arguments.")
        if not set(schema["required"]) <= set(args):
            raise ValueError("Missing required internal read arguments.")
        if any(value is not None and not isinstance(value, (str, int)) for value in args.values()):
            raise ValueError("Internal read arguments must be strings, integers or null.")
        if "chain" in args and args["chain"] not in config.RPC_URLS:
            raise ValueError("Unsupported internal RPC chain.")
        if operation == "inspect_onchain" and args["mode"] not in schema["modes"]:
            raise ValueError("Unsupported internal read mode.")
        if operation == "inspect_onchain":
            if args["mode"] in {"receipt", "tx_summary", "tx_investigate"} and not args.get("tx_hash"):
                raise ValueError("Transaction reads require a transaction hash.")
            if args["mode"] == "call" and (not args.get("to_address") or not (args.get("function_signature") or args.get("function_abi_json"))):
                raise ValueError("Contract reads require a contract and function signature or ABI.")
            if args["mode"] == "logs" and not args.get("address"):
                raise ValueError("Log reads require a contract address.")
        if operation == "check_all_deposits" and not isinstance(args["user_address_or_ens"], str):
            raise ValueError("Position scans require a wallet address or ENS name.")
        for name in ("tx_hash", "address", "to_address", "vault_address", "wallet_address", "token_address", "receiver_address"):
            if args.get(name) is not None:
                pattern = _HEX64_RE if name == "tx_hash" else _HEX40_RE
                if not isinstance(args[name], str) or not pattern.fullmatch(args[name]):
                    raise ValueError("Invalid internal read identifier.")
        if "max_results" in args and (type(args["max_results"]) is not int or not 1 <= args["max_results"] <= 25):
            raise ValueError("Internal read result limit must be between 1 and 25.")
        helper = _load_rpc_helper(operation)
        inspect.signature(helper).bind(**args)
        self.reads.append(operation)
        if operation == "get_wallet_history":
            self.evidence_scopes.add("wallet_history")
        with chain_access.rpc_read_scope(self.budget):
            result = await asyncio.wait_for(helper(**args), timeout=min(90, self.timeout_seconds))
        text = self._redact(str(result))
        if len(text) > self.MAX_RESULT_CHARS:
            text = text[:self.MAX_RESULT_CHARS] + "\nObservation truncated; additional positions or evidence may be omitted."
        return text

    @staticmethod
    def _redact(text):
        for key, value in os.environ.items():
            if value and (key.endswith("_RPC_URL") or key == "ALCHEMY_KEY"):
                text = text.replace(value, "[internal provider]")
        return text


_HEX40_RE = re.compile(r"0x[0-9a-fA-F]{40}")
_HEX64_RE = re.compile(r"0x[0-9a-fA-F]{64}")
_OPERATION_HELPERS = {
    "inspect_onchain": ("ysupport.tools.onchain_tools", "core_inspect_onchain"),
    "check_all_deposits": ("ysupport.tools.vault_position_tools", "core_check_all_deposits"),
    "read_contracts": ("ysupport.tools.onchain_tools", "core_read_contracts"),
    "get_wallet_history": ("ysupport.tools.position_evidence", "core_get_wallet_history"),
    "read_chain_state": ("ysupport.tools.chain_access", "core_read_chain_state"),
    "get_withdrawal_instructions": ("ysupport.tools.vault_position_tools", "core_get_withdrawal_instructions"),
}


def _load_rpc_helper(operation: str):
    import importlib

    module_name, attr_name = _OPERATION_HELPERS[operation]
    return getattr(importlib.import_module(module_name), attr_name)


def main():
    parser = argparse.ArgumentParser(description="Send one read request to this turn's private RPC connection.")
    parser.add_argument("socket_path")
    args = parser.parse_args()
    try:
        packet = sys.stdin.buffer.read(InternalRpcServer.MAX_PACKET_BYTES + 1)
        if len(packet) > InternalRpcServer.MAX_PACKET_BYTES:
            raise ValueError("Internal read request is too large.")
        query = json.loads(packet)
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(100)
            client.connect(args.socket_path)
            client.sendall(json.dumps(query).encode() + b"\n")
            with client.makefile("rb") as stream:
                response = json.loads(stream.readline(InternalRpcServer.MAX_RESULT_CHARS * 8))
        print(json.dumps(response))
        return int(not response.get("ok"))
    except (OSError, ValueError):
        print(json.dumps({"ok": False, "error": "Internal read connection unavailable or request invalid."}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
