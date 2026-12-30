# tenkai logo

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="svg/tenkai-wordmark-dark.svg">
  <img alt="tenkai" src="svg/tenkai-wordmark.svg" height="72">
</picture>

The mark draws the kanji 天 (*ten*, sky) as a tensor network. A vertical bond connects two nodes. The horizontal and diagonal legs end freely. The copper node and its open legs echo the second half of the name, *kai*. Use lowercase **tenkai** in the wordmark, including when linking to the Rust repository.

## Assets

| Use | Light background | Dark background |
| --- | --- | --- |
| Horizontal wordmark | [SVG](svg/tenkai-wordmark.svg) · [PNG](png/tenkai-wordmark-240h.png) | [SVG](svg/tenkai-wordmark-dark.svg) · [PNG](png/tenkai-wordmark-dark-240h.png) |
| Transparent mark | [SVG](svg/tenkai-mark.svg) | [SVG](svg/tenkai-mark-dark.svg) |
| Avatar with room for circular crops | [SVG](svg/tenkai-avatar.svg) · [512 px](png/tenkai-avatar-512.png) · [1024 px](png/tenkai-avatar-1024.png) | [SVG](svg/tenkai-avatar-dark.svg) · [512 px](png/tenkai-avatar-dark-512.png) |

The [adaptive mark](svg/tenkai-mark-auto.svg) and [SVG favicon](svg/favicon.svg) follow the viewer’s color scheme. The favicon uses heavier strokes for small sizes. Raster icons are available at [16](png/favicon-16.png), [32](png/favicon-32.png), [48](png/favicon-48.png) and [180 px](png/apple-touch-icon.png).

## GitHub README

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tensor4all/tensor4all-meta/main/branding/tenkai/svg/tenkai-wordmark-dark.svg">
  <img alt="tenkai" src="https://raw.githubusercontent.com/tensor4all/tensor4all-meta/main/branding/tenkai/svg/tenkai-wordmark.svg" height="64">
</picture>
```

## Regenerating

The [shared exporter](../tools/export_logos.py) draws the mark and outlines IBM Plex Sans SemiBold (SIL Open Font License 1.1). See the [family palette and export instructions](../README.md). The normal mark is 100 units tall, with 12-unit node radii and 8.2-unit strokes.
