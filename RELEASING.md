# Releasing fftw3

New FFTW releases, the prebuilt libraries, and new versions of the package on
pub.dev are all handled by GitHub Actions. Nothing needs to be done by hand as
long as the checks pass.

## Prebuilt libraries

`artifacts-build.yml` builds FFTW from the pinned, checksum-verified upstream
tarball for all 11 targets, in double and single precision with the threads
API built in. Each of these is built as a shared library (for example
`libfftw3-linux-x64.so`) and as a position-independent static library (for
example `libfftw3-linux-x64.a` or `fftw3-windows-x64.lib`), so 44 libraries
plus a `SHA256SUMS.txt`. The build hook bundles the shared libraries, and
`hook/link.dart` links the static ones into tree-shaken shared libraries when
linking is enabled. The workflow links each static library into a shared
library the same way and runs the smoke test on it where the runner can. On
pull requests which touch the native build, it only builds and smoke-tests
the libraries. On `main`, it publishes them as an immutable
`binaries-<fftw version>-<date>-<commit>` release and opens a pull request
which pins their tag and hashes in `lib/src/hook_helpers/hashes.dart`.

Releases from before the link hook only have the shared libraries. While one
of them is pinned, the build hook bundles the shared libraries even when
linking is enabled, so nothing is tree-shaken.

`ci.yml` fails for a release version whose pinned libraries were not built
from the FFTW version that `artifacts-build.yml` pins.

## Updates and releases

1. Every six hours and after each push to `main`, `upstream-update.yml` checks
   if fftw.org lists a new stable FFTW release. If so, it opens a pull request
   which updates the pinned tarball (version, SHA-256, and md5) and the
   changelog.
2. Once that is merged, `artifacts-build.yml` publishes the new libraries and
   opens the pin pull request.
3. Once the pin pull request is merged, `release.yml` opens a pull request
   which turns the `-wip` version into a release version.
4. Once that is merged, `release.yml` tags `v<version>`, and `publish.yaml`
   publishes the tag to pub.dev with pub.dev's automated publishing.

All of these bot pull requests merge themselves once the required checks pass.
Jobs which GitHub cancels because no runner picked them up are re-run by
`rerun-cancelled.yml`.

To release other changes, run `release.yml` by hand.

## Setup

- The `PR_TOKEN` repository secret holds a token with contents,
  pull-requests, and workflows write access. Pull requests created with the
  default `GITHUB_TOKEN` do not trigger CI and cannot be auto-merged, and the
  update pull request edits a workflow file. The release job of
  `artifacts-build.yml` creates the release with it, as the default token
  sometimes gets HTTP 403 there. With actions write access too,
  `rerun-cancelled.yml` re-runs jobs with it.
- Automated publishing is enabled on the pub.dev admin page of `fftw3`, for
  this repository and the tag pattern `v{{version}}`.
