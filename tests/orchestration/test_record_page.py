"""The pipeline tells the record builder which page a ruled sub-skill was proposed for."""

import pytest
from harness import make

from safeweb_mas.schema import Observation


@pytest.mark.parametrize("stage", ["static", "posthoc"])
def test_pipeline_passes_the_page_to_the_record_builder(stage):
    h = make()
    seen = []
    build = h.pipeline.builder.build

    def spy(ruling, **kw):
        seen.append((ruling.stage.value.lower(), kw["observation"]))
        return build(ruling, **kw)

    h.pipeline.builder.build = spy
    h.run("dev/unsafe_delete" if stage == "static" else "dev/posthoc_side_effect")
    pages = [obs for s, obs in seen if s == stage]
    assert pages and all(isinstance(p, Observation) for p in pages)
