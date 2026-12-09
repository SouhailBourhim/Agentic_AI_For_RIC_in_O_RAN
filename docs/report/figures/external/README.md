# Figures taken from published sources

Official documentation (MCP, FlexRIC) and an open-access survey (Polese et al.); the report calls them
« figures reprises ».

This repository is public, so a figure is copied here only when its licence allows redistribution, and it is used
under that licence's conditions: the attribution goes in the report caption, the licence text (or its link, for
CC BY) is here, and the report's annex L repeats what a printed copy needs (the CC BY link, MCP's MIT notice, the
text of the OAI Public License v1.1). Anything else is cited and redrawn in TikZ, as `fig-oran` does for the ETSI specification.
The files are unchanged from their source except as stated below. They are not rebuilt by `build.sh`.
Every source was checked on 2026-12-08, and the matching entries are in `docs/report/references.bib`.

| File | Source | Licence | Report |
|---|---|---|---|
| `polese2023-fig4.pdf` | Polese et al. 2023, fig. 4 | CC BY 4.0 | §2.1 |
| `polese2023-fig5.pdf` | Polese et al. 2023, fig. 5 | CC BY 4.0 | §2.1 |
| `mcp-architecture.mmd`, `.pdf` | MCP documentation, "Architecture overview" | MIT (see below) | §2.4 |
| `flexric-kpm-sequence.png` | FlexRIC README, figure added in release 1.0.0 | OAI Public License v1.1 | §8.2 |

## Polese et al. 2023 (`polese2023-fig4.pdf`, `polese2023-fig5.pdf`)

- **Work:** M. Polese, L. Bonati, S. D'Oro, S. Basagni, T. Melodia, "Understanding O-RAN: Architecture, Interfaces,
  Algorithms, Security, and Research Challenges", *IEEE Communications Surveys & Tutorials*, vol. 25, no. 2,
  pp. 1376–1411, 2023, doi:10.1109/COMST.2023.3239220.
- **Licence:** CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>. Page 1 of the published version says so.
  The arXiv preprint (2202.01032) carries arXiv's non-exclusive distribution licence only, so it was not used.
- **Copy used:** the published version (PDF metadata: IEEE Communications Surveys & Tutorials; 2023; 25; 2), from the
  NSF Public Access Repository, <https://par.nsf.gov/servlets/purl/10488080>, 36 pages, sha256
  `9dde3f90ff227658b07e4113bce32c1838cf9ea295c4e3c81eeb6aa5f04c91e3`.
- **Changes:** each figure is cut out of its page as vector graphics. The caption is not included and nothing is
  redrawn. Commands (poppler 24), in points from the top-left of the page:

  ```bash
  pdftocairo -pdf -f 4 -l 4 -x 46 -y 246 -W 257 -H 192 -paperw 257 -paperh 192 paper.pdf polese2023-fig4.pdf
  pdftocairo -pdf -f 6 -l 6 -x 46 -y 51  -W 257 -H 237 -paperw 257 -paperh 237 paper.pdf polese2023-fig5.pdf
  ```

- **Not taken:** fig. 3, the control loops with their timescales. Its caption says it is "adapted from [12]", which
  is Bonati et al., *IEEE Commun. Mag.*, 2021, a separate publication. The article's CC BY licence does not settle
  the rights in that figure, so `fig-oran` draws the timescales from ETSI's text instead.

## MCP documentation (`mcp-architecture.mmd`, `mcp-architecture.pdf`)

- **Work:** Model Context Protocol documentation, "Architecture overview", version 2026-07-28 (the latest),
  `docs/docs/2026-07-28/learn/architecture.mdx` in <https://github.com/modelcontextprotocol/modelcontextprotocol> at
  commit `b7a22b5b15a5db59de002a08699091e0808b7784`. The diagram is the same in every version, from 2024-11-05 to
  2026-07-28.
- **Licence: MIT.** The repository moved to Apache-2.0 for new code and specifications, and to CC BY 4.0 for new
  documentation, on 2026-01-05 (commit `edeb0b74f`, "update licensing to Apache 2.0 for new contributions");
  contributions made earlier under MIT stay MIT unless their authors relicense them. A blame of the Mermaid block
  (`docs/docs/2024-11-05/learn/architecture.mdx`, lines 43–60, GitHub GraphQL at `b7a22b5`) gives commits `0695a497e`
  (2025-07-25, "Docs redesign") and `30e9872fe` (2025-12-17, "Clarify server-client relationship"), both before
  the move, so the diagram is under MIT; an MIT grant stays valid even if it was later relicensed. The
  2026-07-28 folder is a copy, made by commit `b488c1662` ("Add 2026-07-28 MCP specification"). `LICENSE-MCP.txt` is the repository's `LICENSE`
  at that commit, with the transition note and the Apache-2.0, MIT and CC BY 4.0 texts; the MIT notice is
  "Copyright (c) 2024-2025 Model Context Protocol a Series of LF Projects, LLC." plus its permission paragraph.
- **Changes:** `mcp-architecture.mmd` is the page's Mermaid block, byte for byte (sha256
  `900800b84309256353a0502f03eb5c37fa21dd7aaee3cfc0706cc16bc86c35c3`). The site draws it in the browser, so the PDF
  is our rendering of that unchanged source. It was made by mermaid.ink on 2026-12-08, with Mermaid's default theme,
  as a vector PDF with embedded text, 629 × 346 pt (sha256
  `3654367df660f95787488d9762b060682015384567d10d9fd024b78cb3379fb9`):

  ```bash
  curl -s "https://mermaid.ink/pdf/$(base64 -w0 mcp-architecture.mmd | tr '+/' '-_')?fit" -o mcp-architecture.pdf
  ```

  A PNG from kroki.io (822 × 444 px) was tried first and dropped because it is raster, about 160 dpi at the 13 cm
  the report uses, where the PDF is vector with its text embedded.

## FlexRIC (`flexric-kpm-sequence.png`)

- **Work:** FlexRIC, `fig/4.png` of its README ("The controlling sequence diagram is represented below", for the KPM
  monitoring xApp `xapp_kpm_moni`), <https://gitlab.eurecom.fr/mosaic5g/flexric>, branch `master` at commit
  `1f04cc558ebc8da9de6a620762bc02f5db4ecb4a`. The file was added by commit `933ed967` ("release 1.0.0", 2022-10-21)
  and is byte-identical at both commits. sha256 `b9fb5491ad7baedcddd87897dae0623fcf1fd274c30c79cf56f77dc62428074f`, 695 × 659 px.
- **Licence:** OAI Public License v1.1, the `LICENSE` of that commit, copied here as `LICENSE-OAI-PL-1.1.txt`
  (§5.1 asks that recipients get a copy). There is no `NOTICE` file at that commit.
- **Changes:** none. This PNG is the only form the source has, so the report prints it 12 cm wide (about 150 dpi,
  text about 6 pt).
- **Why this version:** the testbed builds FlexRIC v3.0.0 from <https://github.com/duranta-project/flexric>
  (`xapps/kpm/Dockerfile`). The tag v3.0.0 was read on the gitlab.eurecom.fr repository, whose README links its
  licence badge to that GitHub repository. There the code is CSSL v1.0 and the documentation CC BY 4.0, but the README
  no longer has this diagram (its `fig/4.png` is a Wireshark setting). The procedure it draws is the one our KPM xApp follows
  (`xapps/kpm/xapp_kpm_slices.c`): `init_xapp_api` (E42 setup), `report_sm_xapp_api` (subscription), the callback
  (indication), `rm_report_sm_xapp_api` (subscription delete).

## Looked at and not taken

- **ETSI TS 103 982 (the O-RAN Architecture Description, as published by ETSI) and its figures:** "No part may be reproduced or utilized in
  any form or by any means [...] except as authorized by written permission of ETSI." It is cited, and `fig-oran`
  redraws its content.
- **OAI CN5G, the "basic" deployment figure** (`oai-cn5g-fed`, Collaborative Standards Software License v1.0, which
  allows redistribution): it shows the same network functions as `docs/learn/img/M06-topology.png`, which also has the
  testbed's addresses, slices and RIC. It also names an older UPF (SPGW-U) and a traffic generator the testbed does
  not use.
- **FlexRIC `fig/1.png`** (a multi-RAN testbed with USRPs and srsRAN) does not show this setup. **Polese et al.
  fig. 8** (E2 setup and E2SM-KPM procedures) is reusable, but the FlexRIC diagram shows the same steps for the RIC
  the testbed runs, including its E42 interface.
