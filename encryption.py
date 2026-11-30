import os
import base64
import binascii

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

JOURNAL_CIPHERTEXT_PREFIX = "moodpulse-journal:v1:"


class LegacyPlaintextJournal(ValueError):
    """Raised when a stored journal value is not encrypted in a recognized format."""


def get_encryption_key():
    """Retrieve the AES-256 key from local configuration or Azure Key Vault."""

    import database

    database._read_env_file()

    if os.environ.get("AZURE_KEY_VAULT_URL"):
        secret_name = os.environ.get(
            "JOURNAL_ENCRYPTION_KEY_SECRET_NAME",
            "moodpulse-journal-encryption-key"
        )
        encoded_key = database.key_vault_secret(secret_name)
    else:
        encoded_key = os.environ.get("JOURNAL_ENCRYPTION_KEY")
        if not encoded_key:
            raise RuntimeError("Journal encryption key is missing.")

    try:
        key = base64.b64decode(encoded_key, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("Journal encryption key must be valid base64.") from error

    if len(key) != 32:
        raise ValueError("Encryption key must be 32 bytes.")

    return key


def encrypt_journal(content, user_id):
    """Encrypt journal content using AES-256-GCM."""

    key = get_encryption_key()
    aesgcm = AESGCM(key)

    nonce = os.urandom(12)
    associated_data = f"moodpulse:journal:{user_id}".encode("utf-8")

    ciphertext = aesgcm.encrypt(
        nonce,
        content.encode("utf-8"),
        associated_data
    )

    return JOURNAL_CIPHERTEXT_PREFIX + base64.b64encode(
        nonce + ciphertext
    ).decode("ascii")


def is_encrypted_journal(content):
    return isinstance(content, str) and content.startswith(JOURNAL_CIPHERTEXT_PREFIX)


def decrypt_journal(encrypted_content, user_id):
    """Decrypt journal content using AES-256-GCM."""

    if not isinstance(encrypted_content, str):
        raise TypeError("Encrypted journal content must be text.")

    versioned = is_encrypted_journal(encrypted_content)
    encoded_content = (
        encrypted_content[len(JOURNAL_CIPHERTEXT_PREFIX):]
        if versioned else encrypted_content
    )
    try:
        encrypted_data = base64.b64decode(encoded_content, validate=True)
    except (binascii.Error, ValueError) as error:
        if not versioned:
            raise LegacyPlaintextJournal from None
        raise ValueError("Encrypted journal content is not valid base64.") from error

    if not versioned and len(encrypted_data) < 28:
        raise LegacyPlaintextJournal
    if len(encrypted_data) < 28:
        raise ValueError("Encrypted journal content is truncated.")

    key = get_encryption_key()
    aesgcm = AESGCM(key)
    nonce = encrypted_data[:12]
    ciphertext = encrypted_data[12:]
    associated_data = f"moodpulse:journal:{user_id}".encode("utf-8")

    try:
        plaintext = aesgcm.decrypt(nonce, ciphertext, associated_data)
    except InvalidTag:
        if not versioned:
            try:
                decoded_text = encrypted_data.decode("utf-8")
            except UnicodeDecodeError:
                raise
            if all(char.isprintable() or char in "\r\n\t" for char in decoded_text):
                raise LegacyPlaintextJournal from None
        raise

    return plaintext.decode("utf-8")
