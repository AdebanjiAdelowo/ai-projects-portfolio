# Eyewear identity review

The held-out photo shows thin rose-gold metal, softly squared tinted lenses,
a narrow bridge and thin open temples. One reviewer compared all six pairs
against the reference and the four training photos.

| Scene | Seed | Base SDXL | LoRA |
|---|---:|---|---|
| Matte white | 42 | Six-panel collage of sporty frames with strong reflections | Catalogue collage with cases and several designs. Misses the single-product composition. |
| Matte white | 43 | Pink advertisement with lettering and a visor | One pair with thin metal and squared pink lenses, closer to the reference. The pink backdrop and cylinder miss the matte-white setting. |
| Slate plinth | 42 | Multi-panel mirrored sport frames | Multi-panel result with a slate slab in separate panels. Misses the requested single close-up. |
| Slate plinth | 43 | Single frame on slate, with a pronounced black brow bar | Single pink-tinted frame on slate. Thinner rims resemble the reference more closely. The extra brow bar and rounded contours change the design. |
| Pale blue, three-quarter | 42 | Multi-panel result with reflective sport lenses | Catalogue collage on a pale blue background. Several frame designs and cases obscure product identity. |
| Pale blue, three-quarter | 43 | Blue reflective lenses in a box-like composition | Single angled pair on pale blue. The thick bright-pink plastic frame and dark round lenses differ from the reference. |

The seed-43 outputs generally followed the scenes better than the seed-42
outputs. Frame geometry and materials varied across prompts, so the pilot
shows partial identity retention. The six pairs are a descriptive sample.

The nearest-training-image SigLIP cosine peaked at 0.850 among the 12
generated images, below the exploratory threshold of 0.98. Visual review
found repeated product characteristics, with no clear replication of the
source backgrounds or composition. The controls show limited sensitivity
to some transformations, so subtle copying remains possible.
