# Third-party provenance

No third-party implementation is vendored in this repository. The portable
modules under `src/` are first-party adapters and score-import contracts; they
must not be represented as upstream implementations.

`versions.lock.json` pins the source snapshots used to establish the published
lineage. `fetch.py` can create detached local checkouts for lawful users. It
does not download benchmark data, pretrained weights, or frozen TRIAGE artifacts.

The original AERCA (MIT), TranAD (BSD-3-Clause), MTGFlow (MIT), and PetShop
code/data licence and NOTICE texts are retained under `licenses/`. Their source
trees are intentionally absent. D3R's inspected pinned snapshot did not contain
a clear redistribution licence; D3R therefore remains external-only. There is
no D3R source or licence surrogate in this package.

Example:

```bash
python third_party/fetch.py --project mtgflow --destination external
python third_party/fetch.py --project d3r --destination external
```

Review each upstream project's current terms and dataset access conditions
before using or redistributing anything fetched by this helper.
