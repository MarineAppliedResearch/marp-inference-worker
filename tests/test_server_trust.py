"""The worker remembers the certificate of the server it enrolled with (#18).

The network is stood in for: whether a public authority vouches for the server, and
the certificate it presents.
"""

import os
from pathlib import Path

import certifi
import httpx
import pytest

from marp_inference_worker.installation import server_trust

PEM = "-----BEGIN CERTIFICATE-----\nTHE-SERVERS-OWN\n-----END CERTIFICATE-----\n"


@pytest.fixture
def network(monkeypatch):
    seen = {"asked": 0, "trusted": False, "unreachable": False}

    def publicly_trusted(url):
        if seen["unreachable"]:
            raise httpx.ConnectError("connection refused")
        return seen["trusted"]

    def certificate(address, timeout=None):
        seen["asked"] += 1
        seen["address"] = address
        return PEM

    monkeypatch.setattr(server_trust, "_publicly_trusted", publicly_trusted)
    monkeypatch.setattr(server_trust.ssl, "get_server_certificate", certificate)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    return seen


def test_a_server_no_authority_vouches_for_is_remembered_and_trusted(network, tmp_path):
    bundle = server_trust.apply("https://192.0.2.7:3001", tmp_path)

    assert network["address"] == ("192.0.2.7", 3001)
    assert server_trust.remembered_path(tmp_path).read_text(encoding="ascii") == PEM
    text = Path(bundle).read_text(encoding="utf-8")
    # The public authorities stay trusted, and the server joins them.
    assert Path(certifi.where()).read_text(encoding="utf-8").strip() in text
    assert PEM in text
    assert os.environ["SSL_CERT_FILE"] == str(bundle)


def test_a_server_a_public_authority_vouches_for_changes_nothing(network, tmp_path):
    network["trusted"] = True

    assert server_trust.apply("https://marp.example.org", tmp_path) is None
    assert not server_trust.remembered_path(tmp_path).exists()
    assert network["asked"] == 0
    assert "SSL_CERT_FILE" not in os.environ


def test_plain_http_needs_no_certificate(network, tmp_path):
    assert server_trust.apply("http://localhost:3001", tmp_path) is None
    assert network["asked"] == 0


def test_a_remembered_certificate_is_never_replaced(network, tmp_path):
    server_trust.remembered_path(tmp_path).write_text("THE ONE FIRST TRUSTED\n", encoding="ascii")

    bundle = server_trust.apply("https://192.0.2.7:3001", tmp_path)

    assert network["asked"] == 0
    assert "THE ONE FIRST TRUSTED" in Path(bundle).read_text(encoding="utf-8")


def test_a_server_that_cannot_be_reached_remembers_nothing_and_does_not_stop_the_worker(network, tmp_path):
    network["unreachable"] = True

    assert server_trust.apply("https://192.0.2.7:3001", tmp_path) is None
    assert not server_trust.remembered_path(tmp_path).exists()
    assert "SSL_CERT_FILE" not in os.environ
