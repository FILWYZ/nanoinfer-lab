from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DeploymentContractTest(unittest.TestCase):
    def test_compose_connects_runtime_prometheus_and_grafana(self) -> None:
        compose = yaml.safe_load(
            (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        )
        services = compose["services"]
        self.assertEqual(set(services), {"nanoinfer", "prometheus", "grafana"})
        self.assertEqual(services["nanoinfer"]["gpus"], "all")
        self.assertIn("service_healthy", str(services["prometheus"]["depends_on"]))
        self.assertIn("prometheus", services["grafana"]["depends_on"])
        grafana_volumes = services["grafana"]["volumes"]
        self.assertIn(
            "./deploy/grafana/provisioning/datasources:/etc/grafana/provisioning/datasources:ro",
            grafana_volumes,
        )
        self.assertIn(
            "./deploy/grafana/provisioning/dashboards:/etc/grafana/provisioning/dashboards:ro",
            grafana_volumes,
        )

    def test_every_compose_bind_source_exists_or_is_parameterized(self) -> None:
        compose = yaml.safe_load(
            (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        )
        for service in compose["services"].values():
            for volume in service.get("volumes", ()):  # named volumes have no slash
                source = volume.split(":", maxsplit=1)[0]
                if source.startswith("${") or not source.startswith("."):
                    continue
                self.assertTrue((PROJECT_ROOT / source).exists(), source)

    def test_prometheus_target_and_grafana_dashboard_are_consistent(self) -> None:
        prometheus = yaml.safe_load(
            (PROJECT_ROOT / "deploy/prometheus/prometheus.yml").read_text(
                encoding="utf-8"
            )
        )
        targets = prometheus["scrape_configs"][0]["static_configs"][0]["targets"]
        self.assertEqual(targets, ["nanoinfer:8000"])
        dashboard = json.loads(
            (
                PROJECT_ROOT
                / "deploy/grafana/dashboards/nanoinfer-overview.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(dashboard["uid"], "nanoinfer-overview")
        self.assertGreaterEqual(len(dashboard["panels"]), 9)

    def test_dockerfile_has_cuda_builder_runtime_and_healthcheck(self) -> None:
        dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("-devel-ubuntu", dockerfile)
        self.assertIn("-runtime-ubuntu", dockerfile)
        self.assertIn("TORCH_CUDA_ARCH_LIST", dockerfile)
        self.assertIn("python setup_cuda.py bdist_wheel", dockerfile)
        self.assertIn("dist/nanoinfer-*.whl", dockerfile)
        self.assertNotIn("dist/nanoinfer_cuda-*.whl", dockerfile)
        self.assertIn("HEALTHCHECK", dockerfile)
        self.assertIn("USER nanoinfer", dockerfile)

    def test_images_are_immutable_version_tags(self) -> None:
        compose = yaml.safe_load(
            (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        )
        self.assertRegex(
            compose["services"]["prometheus"]["image"], r"^prom/prometheus:v\d+\.\d+\.\d+$"
        )
        self.assertRegex(
            compose["services"]["grafana"]["image"], r"^grafana/grafana:\d+\.\d+\.\d+$"
        )
        dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
        cuda_version = re.search(r"^ARG CUDA_VERSION=(\S+)$", dockerfile, re.MULTILINE)
        self.assertIsNotNone(cuda_version)
        self.assertRegex(cuda_version.group(1), r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
