# Third-Party Provenance & Non-Vendoring Policy

No third-party detector or upstream RCA implementation is vendored in this
repository. The portable modules under `src/rca/` and `src/baselines/` are
first-party contracts, statistical scoring kernels, and metadata descriptors;
they must not be represented as upstream source trees.

- `versions.lock.json` pins the exact upstream commits and verified key-file
  SHA-256 digests used in the RARE R1 evaluation lineage.
- `fetch.py` creates detached local checkouts for users who wish to rebuild
  end-to-end detector runs on their own workstation. It never downloads
  benchmark datasets, pretrained checkpoints, or frozen artifacts.
- Original license and NOTICE files for permissively licensed upstream projects
  (**AERCA** MIT, **TranAD** BSD-3-Clause, **MTGFlow** MIT, **PetShop**
  Apache-2.0 code / CC-BY-4.0 dataset) are preserved under `licenses/`.
- **D3R**'s pinned source snapshot (`9a812ce92452f4e685e0f468fd4b54b051aef2b7`)
  does not declare a redistribution license; therefore D3R remains strictly
  external-only, with no source code and no license surrogate distributed here.

Example local checkout (into an untracked `external/` directory):

```bash
python third_party/fetch.py --project mtgflow --destination external
python third_party/fetch.py --project d3r --destination external --acknowledge-licence-review
```

Review each upstream project's current terms and dataset access conditions
before using or redistributing anything fetched by this helper.
