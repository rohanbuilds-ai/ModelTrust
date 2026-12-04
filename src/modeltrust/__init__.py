"""ModelTrust Gate — policy-bound admission receipts and verified model loading."""

from modeltrust.admission import AdmissionDecision, evaluate_and_admit, revalidate_receipt
from modeltrust.errors import ExitCode, ModelTrustError, ReasonCode
from modeltrust.evidence import (
    BuiltinSafeTensorsScanner,
    Ed25519PublisherVerifier,
    EvidenceRecord,
    MockScannerAdapter,
    ModelAuditAdapter,
    OpenSSFModelSigningAdapter,
    ProvenanceVerification,
    SignedEvidenceEnvelope,
    load_authenticated_evidence,
    sign_evidence_record,
    sign_manifest_as_publisher,
    sign_with_openssf_ecdsa,
    verify_signed_evidence,
)
from modeltrust.loader import VerifiedLoadResult, load_verified_safetensors_numpy
from modeltrust.manifest import ArtifactManifest, ManifestEntry, build_manifest, load_manifest
from modeltrust.policy import AdmissionPolicy, ArtifactLimits, LoaderRestrictions, load_policy
from modeltrust.receipt import AdmissionReceipt, load_receipt
from modeltrust.trust import (
    KeyRecord,
    RevocationRecord,
    SigstoreIdentityRule,
    TrustState,
    load_trust_state,
)

__version__ = "0.1.1"

__all__ = [
    "AdmissionDecision",
    "AdmissionPolicy",
    "AdmissionReceipt",
    "ArtifactLimits",
    "ArtifactManifest",
    "BuiltinSafeTensorsScanner",
    "Ed25519PublisherVerifier",
    "EvidenceRecord",
    "ExitCode",
    "KeyRecord",
    "LoaderRestrictions",
    "ManifestEntry",
    "MockScannerAdapter",
    "ModelAuditAdapter",
    "ModelTrustError",
    "OpenSSFModelSigningAdapter",
    "ProvenanceVerification",
    "ReasonCode",
    "RevocationRecord",
    "SignedEvidenceEnvelope",
    "SigstoreIdentityRule",
    "TrustState",
    "VerifiedLoadResult",
    "__version__",
    "build_manifest",
    "evaluate_and_admit",
    "load_authenticated_evidence",
    "load_manifest",
    "load_policy",
    "load_receipt",
    "load_trust_state",
    "load_verified_safetensors_numpy",
    "revalidate_receipt",
    "sign_evidence_record",
    "sign_manifest_as_publisher",
    "sign_with_openssf_ecdsa",
    "verify_signed_evidence",
]
