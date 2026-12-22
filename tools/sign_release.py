"""Generate a signed online release manifest from approved release assets."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from app.updates import FILENAMES, canonical, require_https, version
from app.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--generate-key", action="store_true", help="Create a publisher key at the requested path; store it outside the repository")
    parser.add_argument("--base-url")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--notes", default="")
    parser.add_argument("--minimum-app", default="1.0.0")
    parser.add_argument("--maximum-app", default="1.999.999")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/update_manifest.json")
    args = parser.parse_args()
    if args.generate_key:
        if args.key.resolve().is_relative_to(ROOT):
            parser.error("Store the private signing key outside the project")
        private = Ed25519PrivateKey.generate()
        with args.key.open("xb") as key_file:
            key_file.write(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    else:
        private = serialization.load_pem_private_key(args.key.read_bytes(), password=None)
    if not isinstance(private, Ed25519PrivateKey):
        parser.error("The publisher key must be Ed25519")
    public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    print("Publisher public key:", base64.b64encode(public).decode())
    if args.generate_key and not args.assets:
        return
    if not args.base_url or not args.assets:
        parser.error("Signing a release requires --base-url and --assets")
    require_https(args.base_url)
    version(args.minimum_app)
    version(args.maximum_app)
    release = json.loads((ROOT / "release.json").read_text(encoding="utf-8-sig"))
    versions = {"application": release["app_version"], **release["model_versions"]}
    assets = {}
    for component, filename in FILENAMES.items():
        file = args.assets / filename
        if not file.is_file():
            continue
        digest = hashlib.sha256()
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        assets[component] = {"filename": filename, "version": versions[component], "size": file.stat().st_size,
                             "sha256": digest.hexdigest(), "url": args.base_url.rstrip("/") + "/" + filename,
                             "min_app": args.minimum_app, "max_app": args.maximum_app}
    if not assets:
        parser.error("No recognized release assets were found")
    manifest = {"schema": 1, "notes": args.notes, "assets": assets}
    envelope = {"manifest": manifest, "signature": base64.b64encode(private.sign(canonical(manifest))).decode()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
