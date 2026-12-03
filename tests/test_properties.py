"""Hypothesis property-based tests for path validation, manifest determinism, and signatures."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust.crypto import (
    RECEIPT_SIGNATURE_DOMAIN,
    canonical_json_bytes,
    generate_ed25519_keypair,
    sign_ed25519,
    verify_ed25519,
)
from modeltrust.errors import ModelTrustError
from modeltrust.manifest import build_manifest, validate_relative_path


@given(
    prefix=st.text(
        alphabet=st.characters(
            min_codepoint=33,
            max_codepoint=126,
            blacklist_characters="/\\:.",
        ),
        min_size=1,
        max_size=6,
    ),
    bad_tok=st.sampled_from(["/../", "\\", "\x00"]),
    suffix=st.text(
        alphabet=st.characters(
            min_codepoint=33,
            max_codepoint=126,
            blacklist_characters="/\\:.",
        ),
        min_size=1,
        max_size=6,
    ),
)
def test_property_unsafe_paths_always_rejected(prefix: str, bad_tok: str, suffix: str) -> None:
    candidate = f"{prefix}{bad_tok}{suffix}"
    with pytest.raises(ModelTrustError):
        validate_relative_path(candidate)


@given(
    names=st.lists(
        st.from_regex(r"[a-z]{1,6}_[0-9]{1,3}\.safetensors", fullmatch=True),
        min_size=1,
        max_size=4,
        unique=True,
    ),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=20, deadline=None)
def test_property_manifest_deterministic_regardless_of_write_order(
    tmp_path_factory: pytest.TempPathFactory,
    names: list[str],
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    payloads = {
        name: safetensors_save_bytes({"t": rng.standard_normal(4).astype(np.float32)})
        for name in names
    }
    dir_a: Path = tmp_path_factory.mktemp("a")
    dir_b: Path = tmp_path_factory.mktemp("b")

    for name in names:
        (dir_a / name).write_bytes(payloads[name])
    for name in reversed(names):
        (dir_b / name).write_bytes(payloads[name])

    man_a = build_manifest(dir_a)
    man_b = build_manifest(dir_b)
    assert man_a.manifest_sha256 == man_b.manifest_sha256
    assert man_a.entries == man_b.entries


@given(
    payload_dict=st.dictionaries(
        st.text(min_size=1, max_size=12),
        st.integers(min_value=-1000, max_value=1000),
        min_size=1,
        max_size=6,
    ),
    flip_index=st.integers(min_value=0, max_value=63),
)
@settings(max_examples=25, deadline=None)
def test_property_ed25519_signature_fails_on_any_single_bit_flip(
    payload_dict: dict[str, int],
    flip_index: int,
) -> None:
    _, priv_pem, pub_pem = generate_ed25519_keypair()
    payload = canonical_json_bytes(payload_dict)
    sig_b64 = sign_ed25519(priv_pem, payload, domain=RECEIPT_SIGNATURE_DOMAIN)
    assert verify_ed25519(pub_pem, payload, sig_b64, domain=RECEIPT_SIGNATURE_DOMAIN)

    raw_sig = bytearray(base64.b64decode(sig_b64))
    raw_sig[flip_index] ^= 0x01
    mutated_b64 = base64.b64encode(bytes(raw_sig)).decode("ascii")
    assert not verify_ed25519(pub_pem, payload, mutated_b64, domain=RECEIPT_SIGNATURE_DOMAIN)
