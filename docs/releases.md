# Releasing Ekroe

Work on `dev` and open a pull request to merge into `main`. Track bugs,
feature requests and performance reports in GitHub Issues. Assign an
issue to a milestone once you plan to ship it in that release.

GitHub already has `bug`, `enhancement` and `documentation`. The
[local plan](../.github/planning.json) lists proposed labels and milestones.
GitHub won't create them automatically. Create any missing labels before
merging the templates that use them.

## Versions

Use [Semantic Versioning](https://semver.org/). The public interface is the
[CLI](configuration.md#command-arguments), including input formats, JSON
results, exit status and environment variables.

- Before 1.0, use a patch release for compatible fixes and a minor release
  for features or breaking changes. Explain how to update existing scripts
  when a change breaks compatibility.
- From 1.0, use a major release for breaking changes, a minor release for
  compatible features and a patch release for compatible fixes.

Add user-visible changes under [Unreleased](../CHANGELOG.md#unreleased).
In the release PR, set the same version in `Cargo.toml` and `Cargo.lock`.
Keep `publish = false`. Move the entries under a dated heading such as
`## 0.2.0 - YYYY-MM-DD` and leave the Unreleased section empty.

## v0.2.0 acceptance criteria

- [ ] Check that formatting, Clippy, debug and release tests and the locked
  release build pass on Windows x64 and Linux x64. The required
  `Format, clippy, tests` check passes only if both jobs succeed.
- [ ] Check that each binary prints `ekroe 0.2.0` for `--version`. Run the
  [quick start](../README.md#quick-start) with Qwen3-0.6B. In one process,
  check for `" Athens. The capital"` without the trailing space and
  `"100 years"` with it. Repeat the first prompt and check the reply again.
- [ ] Run the [sample commands](validation.md#sample-commands). GPT-2
  returns `[1,1,1,4]` and generates `"hahaha."` from `ha ha!`. The Qwen3
  sample returns `[2,4,4,4]`.
- [ ] Check that `run` returns one JSON reply per line and answers the
  [next request after an error](validation.md#independent-requests).
  [Verify request isolation](experiments/02-the-second-prompt.md#verify-request-isolation)
  with BF16 packing off and on. Record whether the CPU used packing.
- [ ] Run the CLI from another process and parse the JSON it returns on
  success. Try an invalid command. It should exit with a nonzero status,
  write an error to stderr and leave stdout empty.
- [ ] Record one pretrained [reference check](validation.md#reference-checks)
  with the checkpoint revision, prompt and generated IDs. Compare greedy
  output with the reference and investigate any difference.
- [ ] Repeat the [Qwen3 benchmark](benchmarks.md#run-it-on-another-machine)
  on the same hardware as the baseline. Compare load time, first prompt,
  tokens/s, peak RAM and total time for 32 and 128 tokens. Confirm packing
  preserves the IDs and explain any regression in the PR.
- [ ] Verify the version, changelog, supported models and limitations.
  Resolve or explicitly defer open release issues.
- [ ] Compare [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES) with the
  versions in `Cargo.lock` and the license files in each crate. Update
  the notices when dependencies change.

After merging, verify CI on the exact `main` commit. Tag it `v0.2.0`
and build both archives from that tag. Include the CLI, sample files,
quick start, `LICENSE` and `THIRD_PARTY_NOTICES`. Run `rustc --print sysroot`
with the toolchain used for each build. From `share/doc/rust/` under that
path, copy `COPYRIGHT-library.html` and the `licenses/` directory into
the archive root.

Verify each archive's SHA-256 checksum, extract it into a clean directory,
check that the license files and notices are present and rerun the examples.
Publish the archives, checksums and release notes on GitHub. Download
both archives and `SHA256SUMS`, verify the checksums and close the milestone.
