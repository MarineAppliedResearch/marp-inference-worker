"""Trusting the MARP server a worker enrolled with, whatever its certificate (#18).

A MARP server on a laboratory machine or a bare IP address serves https with a
certificate it made itself, which no public authority vouches for, so the worker
refused it. The fix was manual: build a certificate file and start the worker with
SSL_CERT_FILE pointing at it.

Instead the worker remembers the server's certificate the first time it talks to it --
at enrolment, or at the first launch of a worker enrolled before this -- and trusts it
from then on, beside the public authorities. Every connection the worker makes goes
through httpx, which reads SSL_CERT_FILE, so pointing that at one file covers them all.

A server whose certificate a public authority does vouch for is left as it is: nothing
is remembered, and nothing changes.
"""

import os
import ssl
from pathlib import Path
from urllib.parse import urlparse

import certifi
import httpx

# The server's own certificate, as it was when the worker first met it.
REMEMBERED_NAME = "coordinator-certificate.pem"

# The public authorities and that certificate, in one file: what SSL_CERT_FILE names.
TRUST_NAME = "coordinator-trust.pem"


# remembered_path()
# Where the server's certificate is kept.
# Inputs: the worker's state directory.
# Output: the path, whether or not the file exists.
def remembered_path(state_dir: Path) -> Path:
    return Path(state_dir) / REMEMBERED_NAME


# _publicly_trusted()
# Whether the server's certificate is one the public authorities vouch for.
# Inputs: the server's address.
# Output: True when a connection verifies, False when it fails for the certificate.
# Any other failure -- the server is not up -- is raised: that is not a reason to
# remember a certificate, and remembering nothing is the safe answer to it.
def _publicly_trusted(coordinator_url: str) -> bool:
    try:
        httpx.get(coordinator_url, timeout=10, trust_env=False, verify=certifi.where())
        return True
    except httpx.ConnectError as error:
        if isinstance(error.__context__, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(error):
            return False
        raise


# remember()
# Keeps the server's certificate, when the server is https and no public authority vouches for it.
# Inputs: the server's address and the worker's state directory.
# Output: True when a certificate is now remembered, whether just now or before.
# Kept once: a certificate already remembered is never replaced behind anybody's back,
# because the one remembered is the one the worker decided to trust. A server that has
# changed its certificate is enrolled with again.
def remember(coordinator_url: str, state_dir: Path) -> bool:
    path = remembered_path(state_dir)
    if path.is_file():
        return True
    address = urlparse(coordinator_url)
    if address.scheme != "https" or not address.hostname:
        return False
    if _publicly_trusted(coordinator_url):
        return False
    pem = ssl.get_server_certificate((address.hostname, address.port or 443), timeout=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pem, encoding="ascii")
    return True


# trust_file()
# Writes the public authorities and the remembered certificate into one file.
# Inputs: the worker's state directory.
# Output: that file, or None when no certificate is remembered.
# Written afresh each time, so an update to the public authorities is picked up.
def trust_file(state_dir: Path) -> Path | None:
    remembered = remembered_path(state_dir)
    if not remembered.is_file():
        return None
    bundle = Path(state_dir) / TRUST_NAME
    public = Path(certifi.where()).read_text(encoding="utf-8")
    temporary = bundle.with_suffix(".tmp")
    temporary.write_text(public.rstrip("\n") + "\n\n# The MARP server this worker enrolled with\n"
                         + remembered.read_text(encoding="ascii"), encoding="utf-8")
    temporary.replace(bundle)
    return bundle


# apply()
# Has every connection from this process, and from what it starts, trust the server.
# Inputs: the server's address and the worker's state directory.
# Output: the trust file in use, or None when none is needed.
# Remembers the certificate first when none is, so a worker enrolled before this
# needs nothing doing to it. A server that cannot be reached remembers nothing and
# the worker starts as it always has, to fail and retry as it always has.
def apply(coordinator_url: str, state_dir: Path) -> Path | None:
    try:
        remember(coordinator_url, state_dir)
    except (OSError, httpx.HTTPError):
        pass
    bundle = trust_file(state_dir)
    if bundle is not None:
        os.environ["SSL_CERT_FILE"] = str(bundle)
    return bundle
