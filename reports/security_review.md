# Stage 15 security review

Scope: the Debian Docker application, Python lock, base package inventory, and
synthetic inputs. This was a defensive review and regression check, not an
exhaustive penetration test. The deployment is a single-operator prototype.
Do not expose it to untrusted clients or use confidential banking data.

## Findings and disposition

- **Critical upstream severity, patched in the lock:** Pillow was updated from
  12.1.0 to 13.0.0, including fixes for the reviewed
  [JPEG](https://github.com/advisories/GHSA-8g5g-8vmr-9782) and
  [TIFF](https://github.com/advisories/GHSA-332p-7hrc-92wf) issues. Not all
  affected Pillow operations were used by this application. The locked
  Streamlit version was updated to 1.68.0 to support this Pillow version and
  address advisory matches in 1.52.2. PyArrow was updated to 23.0.1 for the
  [IPC issue](https://github.com/advisories/GHSA-rgxp-2hwp-jwgg).
- **Critical upstream severity, patched in the lock and mitigated in the
  application:** sentence-transformers 5.6.0 addresses the
  [local checkpoint trust bypass](https://github.com/advisories/GHSA-jhr6-gm9c-rqjv).
  Both model adapters now validate an exact snapshot file allowlist and verify
  SHA-256 for weights, model/processor configuration and tokenizer files before
  model initialization. The configuration digests were independently checked
  against the pinned upstream tree's Git blob identities. Compose mounts the
  cache read-only. Acquisition is an explicit separate operation and must not
  run concurrently with inference against the same volume. BLIP's pinned
  checkpoint still requires the restricted PyTorch weights-only loader.
- **High upstream severity, patched in the lock:** Transformers 4.57.6
  matched advisories including
  [GHSA-29pf-2h5f-8g72](https://github.com/advisories/GHSA-29pf-2h5f-8g72)
  and [GHSA-x9r9-c232-4q39](https://github.com/advisories/GHSA-x9r9-c232-4q39).
  The updated lock uses 5.10.2. The CPU PyTorch 2.10.0 lock still matches
  [GHSA-rrmf-rvhw-rf47](https://github.com/advisories/GHSA-rrmf-rvhw-rf47)
  (Low upstream severity); the app does not expose TorchScript compilation.
  A later PyTorch/torchvision upgrade requires CPU feature and model tests.
- **High deployment concern, open outside the application:** the service
  publishes to host loopback, but [Docker's port publishing documentation](https://docs.docker.com/engine/network/port-publishing/)
  warns that Engine versions before 28.0.0 can expose localhost-published
  ports to peers on the same L2 network. The tested host reports 26.1.5.
  No permissions or firewall settings on the host were changed, and lateral
  reachability was not tested. Before using a shared network, upgrade to a
  supported engine with the fix or have an administrator verify effective
  network isolation. Keep local-only use on the QA host.
- **Medium, intentionally open:** anyone who can reach the app can browse its
  shared history. SQLite does not provide application-level authorization,
  encryption, or deletion/retention. Named volumes are not a privacy boundary
  from the Docker administrator. Streamlit XSRF/CORS checks and suppression
  of detailed browser errors are enabled, but are not authentication. The
  verbose startup banner was disabled to avoid discovering and logging an
  external IP address at startup.
  Require access control and a data lifecycle policy before wider use.
- **Medium, intentionally open:** Python still hands user image bytes to native
  decoders in the web process. Byte, pixel, dimension and frame checks limit
  common resource issues, but do not replace decoder isolation, sandboxing,
  rate limits, or future patching.

## Checks and boundaries

- Image intake allows PNG, JPEG, and single-page TIFF by decoded type. The
  encoded size cap is 10 MiB, with up to 20 million pixels, maximum side
  10,000, minimum side 32, and integrity checks. JPEG/PNG geometry, invalid
  files, corrupt/truncated images, disallowed types, excessive dimensions and
  multipage rejection are covered by synthetic tests.
- The browser filename does not become an OS path or a SQL value. A synthetic
  path-like filename and free-text marker were checked at the UI boundary.
  SQLite uses bound values and a configured path restricted to its database
  directory. Original images and standalone descriptions do not go into
  SQLite or worker scratch files; normalized/original submitted field values
  and model evidence do persist in SQLite. No absence-of-PII claim is possible
  for arbitrary submitted data.
- The Compose process runs as UID/GID 10001, drops all capabilities, requests
  no-new-privileges, and uses no GPU, writable model mount, Docker socket, or
  secret injection. The model and dataset mounts are read-only; DB, cache and
  outputs remain writable. Browser inference still needs a published port;
  offline Hub settings are not a general egress firewall. The offline Docker
  test and profile runs used Docker's network-disabled mode.
- Python inventory: [OSV querybatch](https://google.github.io/osv.dev/api/)
  checked 58 initial and 70 final package/version pairs on 2026-12-02; CPU
  wheel versions were matched by base release number. The final lookup
  returned matches for torch only. IDs from multiple
  databases can describe the same advisory. The Bookworm dpkg source inventory
  was compared to the [Debian Security Tracker](https://security-tracker.debian.org/tracker/);
  the comparison found no outstanding entries labeled High for that inventory,
  but did find lower and unassigned entries. This comparison excludes the
  host kernel, Docker daemon, the upstream Python binary, and embedded native
  libraries that are not Debian packages. A separate complete SBOM scan and
  ongoing patch process are recommended; no clean-image guarantee is implied.
