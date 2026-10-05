"""Public-key signatures for model artefacts and revocations (Ed25519).

The federation signs with its private key; hospitals verify with the public key only, so a hospital
cannot produce a valid model or revocation. This replaces the shared-key HMAC of earlier versions,
which every node had to hold (and so any node could have forged); old artefacts signed that way are
still verified with the shared key and reported as such.

Keys: FEDXAI_SIGNING_PRIVATE_KEY_FILE (federation only) and FEDXAI_SIGNING_PUBLIC_KEY_FILE (every
node), PEM files. In development a key pair is created on first use next to the registry
(data/federation/keys/), but only while nothing has been signed yet (`create`): once models or
revocations are signed, a missing key is an error to fix by restoring the key files, never a reason
to make a new key that would leave every signed model unverifiable. Outside development a missing
private key means models cannot be signed.
"""

import os
from typing import Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


class SigningError(Exception):
    pass


class FederationKeys:
    def __init__(self, key_dir: str, private_path: Optional[str] = None, public_path: Optional[str] = None,
                 create: bool = True) -> None:
        self.private_path = private_path or os.getenv("FEDXAI_SIGNING_PRIVATE_KEY_FILE") or os.path.join(key_dir, "federation_signing_key.pem")
        self.public_path = public_path or os.getenv("FEDXAI_SIGNING_PUBLIC_KEY_FILE") or os.path.join(key_dir, "federation_public_key.pem")
        self._private: Optional[Ed25519PrivateKey] = None
        self._public: Optional[Ed25519PublicKey] = None
        if create and not os.path.exists(self.public_path) and not os.path.exists(self.private_path) \
                and os.getenv("ENVIRONMENT", "development") == "development":
            self._create(key_dir)

    def _create(self, key_dir: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.private_path)), exist_ok=True)
        private = Ed25519PrivateKey.generate()
        try:  # exclusive: when two threads or processes start at once, only one key pair is made
            f = open(self.private_path, "xb")
        except FileExistsError:
            return
        with f:
            f.write(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
        try:
            os.chmod(self.private_path, 0o600)
        except OSError:  # Windows: file permissions are managed differently
            pass
        with open(self.public_path, "wb") as f:
            f.write(self.public_pem(private.public_key()))

    @staticmethod
    def public_pem(key: Ed25519PublicKey) -> bytes:
        return key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)

    @property
    def public(self) -> Ed25519PublicKey:
        if self._public is None:
            if os.path.exists(self.public_path):
                with open(self.public_path, "rb") as f:
                    self._public = serialization.load_pem_public_key(f.read())
            elif os.path.exists(self.private_path):
                self._public = self._load_private().public_key()
            else:
                raise SigningError(f"No federation public key at {self.public_path}: restore the federation key files "
                                   "(or set FEDXAI_SIGNING_PUBLIC_KEY_FILE)")
        return self._public

    def _load_private(self) -> Ed25519PrivateKey:
        if self._private is None:
            if not os.path.exists(self.private_path):
                raise SigningError("This node holds no federation signing key, so it cannot sign models or revocations")
            with open(self.private_path, "rb") as f:
                self._private = serialization.load_pem_private_key(f.read(), password=None)
        return self._private

    @property
    def key_id(self) -> str:
        """Short fingerprint of the public key, stored with each signature."""
        digest = hashes.Hash(hashes.SHA256())
        digest.update(self.public_pem(self.public))
        return digest.finalize().hex()[:16]

    def sign(self, data: bytes) -> str:
        return self._load_private().sign(data).hex()

    def verify(self, data: bytes, signature_hex: Optional[str]) -> bool:
        if not signature_hex:
            return False
        try:
            self.public.verify(bytes.fromhex(signature_hex), data)
            return True
        except (InvalidSignature, ValueError):
            return False
