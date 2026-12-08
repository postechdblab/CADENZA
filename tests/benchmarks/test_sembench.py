"""Offline tests: no LOTUS, model downloads, credentials, or API requests."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class CatalogTests(unittest.TestCase):
    def test_paper_workload_has_55_queries(self):
        from benchmarks.sembench.catalog import QUERY_IDS
        self.assertEqual({k: len(v) for k, v in QUERY_IDS.items()}, {
            "movie": 10, "animals": 10, "mmqa": 11, "ecomm": 14, "cars": 10,
        })
        self.assertEqual(len({(s, q) for s, ids in QUERY_IDS.items() for q in ids}), 55)

    def test_unknown_scenarios_and_ids_are_rejected(self):
        from benchmarks.sembench.catalog import resolve_query
        for scenario, query in [("../movie", "1"), ("biodex", "1"),
                                ("movie", "11"), ("mmqa", "3b")]:
            with self.subTest(scenario=scenario, query=query):
                with self.assertRaises(ValueError):
                    resolve_query(scenario, query)
        self.assertEqual(resolve_query("mmqa", "Q2a"), ("mmqa", "2a"))

    def test_cli_lists_queries_without_importing_runtime_dependencies(self):
        proc = subprocess.run([
            sys.executable, "-S", "-m", "benchmarks.sembench", "--list",
        ], cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(proc.stdout.splitlines()), 55)
        self.assertIn("mmqa\t2a", proc.stdout)

    def test_every_catalog_entry_has_an_implementation(self):
        from benchmarks.sembench.catalog import QUERY_IDS
        root = Path(__file__).resolve().parents[2] / "benchmarks/sembench/queries"
        for scenario, ids in QUERY_IDS.items():
            if scenario in {"cars", "ecomm"}:
                for qid in ids:
                    tree = ast.parse((root / scenario / f"q{qid}.py").read_text())
                    self.assertTrue(any(isinstance(n, ast.FunctionDef) and n.name == "run"
                                        for n in tree.body))
            else:
                tree = ast.parse((root / f"{scenario}.py").read_text())
                methods = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
                self.assertTrue({f"_execute_q{q}" for q in ids}.issubset(methods))

    def test_query_bodies_and_specs_match_recorded_source_fingerprints(self):
        root = Path(__file__).resolve().parents[2] / "benchmarks/sembench"
        manifest = json.loads((root / "source_manifest.json").read_text())
        count = 0
        for record in manifest["files"]:
            path = root / record["path"]
            if "query_ast_sha256" in record:
                functions = {n.name: n for n in ast.walk(ast.parse(path.read_text()))
                             if isinstance(n, ast.FunctionDef)}
                for name, expected in record["query_ast_sha256"].items():
                    # Python 3.12 adds empty type_params; fingerprints originate
                    # from Python 3.9 ASTs. Ignore that syntax-free version detail.
                    for node in ast.walk(functions[name]):
                        if getattr(node, "type_params", None) == []:
                            del node.type_params
                    digest = hashlib.sha256(ast.dump(functions[name], include_attributes=False).encode()).hexdigest()
                    self.assertEqual(digest, expected, f"{record['path']}:{name}")
                    count += 1
            elif record["path"].startswith("specs/"):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["source_sha256"])
        self.assertEqual(count, 55)


class ExecutionTests(unittest.TestCase):
    def test_movie_count_query_executes_with_real_csv_and_dataframe(self):
        import pandas as pd
        from benchmarks.sembench.runner import execute_query
        config = SimpleNamespace(common=SimpleNamespace(sample_size=50),
                                 logical=SimpleNamespace(b_log=3))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "movie/data/sf_10"
            directory.mkdir(parents=True)
            (directory / "Reviews.csv").write_text(
                "id,reviewId,reviewText\ntaken_3,1,Good\ntaken_3,2,Bad\nother,3,Good\n")
            # Replace only the external semantic model boundary, not the query/loader.
            def semantic_filter(frame, **kwargs):
                return frame[frame["reviewText"] == "Good"]
            with patch.object(pd.DataFrame, "sem_filter", semantic_filter, create=True):
                result = execute_query("movie", "3", files_dir=tmp, scale_factor=10,
                                       cadenza_config=config)
            self.assertEqual(result.to_dict("list"), {"positive_review_cnt": [1]})

    def test_data_validation_precedes_importing_queries(self):
        from benchmarks.sembench.runner import execute_query
        with tempfile.TemporaryDirectory() as tmp:
            with patch("benchmarks.sembench.runner.import_module") as load:
                with self.assertRaises(FileNotFoundError):
                    execute_query("movie", "3", files_dir=tmp, scale_factor=10,
                                  cadenza_config=SimpleNamespace())
                load.assert_not_called()
        with self.assertRaises(ValueError):
            execute_query("cars", "1", files_dir=".", scale_factor=0,
                          cadenza_config=SimpleNamespace())

    def test_csv_context_uses_explicit_scale_directory(self):
        from benchmarks.sembench.context import QueryContext
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "movie/data/sf_10"
            directory.mkdir(parents=True)
            (directory / "Reviews.csv").write_text("reviewId,reviewText\n7,Good\n")
            context = QueryContext(Path(tmp), "movie", 10, SimpleNamespace())
            self.assertEqual(context.load_data("Reviews.csv")["reviewId"].tolist(), [7])

    def test_dispatch_passes_original_cars_root_and_scale_factor(self):
        from benchmarks.sembench.runner import execute_query
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cars/data/sf_10").mkdir(parents=True)
            module = SimpleNamespace(run=lambda directory, scale: (directory, scale))
            with patch("benchmarks.sembench.runner.import_module", return_value=module):
                result = execute_query("cars", "Q1", files_dir=tmp, scale_factor=10,
                                       cadenza_config=SimpleNamespace())
            self.assertEqual(result, (str(Path(tmp) / "cars"), 10))

    def test_dispatch_restores_query_local_config_overrides_on_failure(self):
        from benchmarks.sembench.runner import execute_query
        config = SimpleNamespace(common=SimpleNamespace(sample_size=50),
                                 logical=SimpleNamespace(b_log=3))

        class FailingQuery:
            def __init__(self, *args):
                pass

            def _execute_q2a(self):
                config.common.sample_size = 10
                config.logical.b_log = 1
                raise RuntimeError("query failed")

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "mmqa/data/sf_10").mkdir(parents=True)
            with patch("benchmarks.sembench.runner.import_module",
                       return_value=SimpleNamespace(CadenzaRunner=FailingQuery)):
                with self.assertRaisesRegex(RuntimeError, "query failed"):
                    execute_query("mmqa", "2a", files_dir=tmp, scale_factor=10,
                                  cadenza_config=config)
        self.assertEqual((config.common.sample_size, config.logical.b_log), (50, 3))


class SeedTests(unittest.TestCase):
    def test_ecomm_seed_query_escapes_paths_and_closes_connection_on_failure(self):
        from benchmarks.sembench.queries.ecomm.common import _cached_gt_ids
        statements = []
        class Connection:
            closed = False
            def execute(self, statement):
                statements.append(statement)
                if statement == "SELECT id":
                    raise RuntimeError("bad SQL")
                return self
            def close(self):
                self.closed = True
        connection = Connection()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules, {"duckdb": SimpleNamespace(connect=lambda: connection)}):
                with patch.dict("os.environ", {"ECOMM_SEED_CACHE_DIR": tmp}):
                    with self.assertRaisesRegex(RuntimeError, "bad SQL"):
                        _cached_gt_ids(1, "/data/O'Brien/sf_1", "id", "SELECT id", "filter")
        self.assertTrue(connection.closed)
        self.assertEqual(statements[0], "set file_search_path = '/data/O''Brien/sf_1'")

    @unittest.skipUnless(sys.version_info >= (3, 11),
                         "TOML seed execution requires the documented Python 3.11+ workload runtime")
    def test_all_bundled_seed_specs_are_parseable(self):
        import tomllib
        root = Path(__file__).resolve().parents[2] / "benchmarks/sembench/specs"
        tomls = list((root / "ecomm").glob("*.toml"))
        self.assertEqual(len(tomls), 14)
        for path in tomls:
            self.assertTrue(tomllib.loads(path.read_text())["definition"]["ground_truth"])
        for qid in ("2a", "2b", "7"):
            self.assertTrue(json.loads((root / "mmqa" / f"q{qid}.json").read_text())["ground_truth"])

    def test_mmqa_seed_pairs_keep_gold_alignment(self):
        import pandas as pd
        from benchmarks.sembench.queries.mmqa_seeds import load_join_seeds, _load_gt_pairs
        pairs = _load_gt_pairs("2a")
        identifier, image = pairs[0]
        left = pd.DataFrame({"image_filepath": [f"/images/{image}", "/images/negative.jpg"]})
        right = pd.DataFrame({"ID": [identifier, "not-gold"]})
        first, second = load_join_seeds("2a", left_df=left, right_df=right,
                                       left_id_col="image_filepath", right_id_col="ID",
                                       left_holds_table=False, n_pos=1, n_neg=0)
        self.assertEqual(first["image_filepath"].tolist(), [f"/images/{image}"])
        self.assertEqual(second["ID"].astype(str).tolist(), [str(identifier)])


if __name__ == "__main__":
    unittest.main()
