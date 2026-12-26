mod element;
mod preprocess;
mod world;

pub use element::{
    CompiledTypstLayout, ExtractedTypstLink, PreparedTypstSegment, TypstCompileDiagnostic,
    TypstFrameElement, TypstGlyphCluster, TypstLinkRegion, TypstValidationReport,
    format_typst_diagnostics, try_extract_rounded_rect_quad, validate_typst_document,
    validate_typst_document_with_links,
};
pub use preprocess::{
    OffsetMap, TypstCodeBlock, TypstDocumentSegment, TypstInlineCodeSpan, convert_math_to_typst,
    escape_typst_plain_text, extract_inline_code_spans, looks_like_latex_math,
    preprocess_typst_segment, preprocess_typst_segment_strict, segment_typst_document,
};
pub use typst;
pub use typst_layout;
pub use typst_syntax;
pub use world::{
    TypstFontCatalog, TypstRenderStyle, ZedTypstWorld, hsla_to_typst_hex, is_library_math_symbol,
    resolve_gpui_font_id, set_user_typst_preamble, user_typst_preamble,
};

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;

    use collections::HashMap;
    use gpui::{ParentElement as _, Render, Styled as _, TestAppContext, Window, div, px, size};

    use super::*;

    #[test]
    fn compiles_native_typst_math_and_arrows() {
        let catalog = TypstFontCatalog::base();
        let source = "$ -> \"Mind LLM\" -> $";
        let segment =
            PreparedTypstSegment::new(source, 0..source.len(), &HashMap::default(), catalog);
        let layout = segment.layout_for_style(&TypstRenderStyle::default());

        assert!(layout.size().width > px(10.0));
        assert!(layout.size().height > px(5.0));
        assert!(
            layout.rendered_text().contains('→'),
            "expected right arrow in rendered text, got {:?}",
            layout.rendered_text()
        );
        assert!(layout.rendered_text().contains("Mind LLM"));
    }

    #[test]
    fn converts_legacy_latex_math_via_mitex() {
        let catalog = TypstFontCatalog::base();
        let source = "Flow: $\\rightarrow$ Mind LLM $\\rightarrow$ output and $\\frac{a + b}{2}$";
        let segment =
            PreparedTypstSegment::new(source, 0..source.len(), &HashMap::default(), catalog);
        let layout = segment.layout_for_style(&TypstRenderStyle::default());

        assert!(
            layout.rendered_text().contains("Flow:"),
            "expected Flow: in {:?}",
            layout.rendered_text()
        );
        assert!(
            layout.rendered_text().contains('→'),
            "expected arrow from \\rightarrow in {:?}",
            layout.rendered_text()
        );
        assert!(layout.rendered_text().contains("Mind LLM"));
    }

    #[test]
    fn recovers_gracefully_during_streaming_incomplete_tokens() {
        let catalog = TypstFontCatalog::base();
        let full = "= Architecture\n\n*Bold streaming* with #link(\"file:///tmp/test.rs\")[test.rs] and $ sum_(i=1)^n x_i $";
        for cutoff in 1..full.len() {
            if !full.is_char_boundary(cutoff) {
                continue;
            }
            let prefix = &full[..cutoff];
            let segment = PreparedTypstSegment::new(
                prefix,
                0..prefix.len(),
                &HashMap::default(),
                catalog.clone(),
            );
            let layout = segment.layout_for_style(&TypstRenderStyle {
                page_width_pt: Some(420.0),
                ..TypstRenderStyle::default()
            });
            assert!(
                layout.size().height >= px(0.0),
                "streaming prefix failed at cutoff {cutoff}: {prefix:?}"
            );
        }
    }

    #[test]
    fn segments_fenced_code_blocks_and_preserves_typst_tables() {
        let doc = "= Summary\n\n#table(\n  columns: 2,\n  [*Key*], [*Value*],\n  [Mode], [Typst],\n)\n\n```rust path/to/lib.rs#L1-L3\nfn main() {}\n```\n\nAfter code.";
        let segments = segment_typst_document(doc);
        assert_eq!(segments.len(), 3);
        assert!(matches!(
            &segments[0],
            TypstDocumentSegment::TypstMarkup { .. }
        ));
        match &segments[1] {
            TypstDocumentSegment::FencedCodeBlock(block) => {
                assert_eq!(
                    block.info_string.as_deref(),
                    Some("rust path/to/lib.rs#L1-L3")
                );
                assert_eq!(&doc[block.content_range.clone()], "fn main() {}\n");
            }
            other => panic!("expected fenced code block, got {other:?}"),
        }
        assert!(matches!(
            &segments[2],
            TypstDocumentSegment::TypstMarkup { .. }
        ));
    }

    #[test]
    fn denies_arbitrary_filesystem_reads() {
        let catalog = TypstFontCatalog::base();
        let world =
            ZedTypstWorld::new("", "#read(\"/etc/passwd\")", catalog).expect("world creation");
        let compiled = typst::compile::<typst_layout::PagedDocument>(&world);
        assert!(
            compiled.output.is_err(),
            "expected hermetic world to deny #read(\"/etc/passwd\")"
        );
    }

    struct TestTypstView {
        segment: Arc<PreparedTypstSegment>,
    }

    impl Render for TestTypstView {
        fn render(
            &mut self,
            _window: &mut Window,
            _cx: &mut gpui::Context<Self>,
        ) -> impl gpui::IntoElement {
            div().w(px(500.0)).child(TypstFrameElement::new(
                self.segment.clone(),
                TypstRenderStyle {
                    page_width_pt: Some(500.0),
                    ..TypstRenderStyle::default()
                },
            ))
        }
    }

    #[gpui::test]
    fn renders_typst_glyphs_and_shapes_in_gpui_window(cx: &mut TestAppContext) {
        let source = "= Native Typst\n\n$ -> \"Mind LLM\" -> $\n\n#table(columns: 2, [A], [B])\n\n#circle(radius: 8pt, fill: blue)";
        let segment = cx.update(|cx| {
            let catalog = TypstFontCatalog::global_or_init(cx);
            let mut inline_links: HashMap<Range<usize>, gpui::SharedString> = HashMap::default();
            let _ = &mut inline_links;
            Arc::new(PreparedTypstSegment::new(
                source,
                0..source.len(),
                &inline_links,
                catalog,
            ))
        });

        let (_view, cx) = cx.add_window_view(|_window, _cx| TestTypstView {
            segment: segment.clone(),
        });
        cx.simulate_resize(size(px(600.0), px(400.0)));
        cx.run_until_parked();

        cx.update(|_window, cx| {
            let world = ZedTypstWorld::new("", "Math $x$", TypstFontCatalog::base())
                .expect("world creation");
            let doc = typst::compile::<typst_layout::PagedDocument>(&world)
                .output
                .expect("document compiles");
            let mut found_font = false;
            for (_, item) in doc.pages()[0].frame.items() {
                if let typst::layout::FrameItem::Text(text_item) = item {
                    let font_id = resolve_gpui_font_id(cx.text_system(), &text_item.font)
                        .expect("register_font_face succeeds on platform text system");
                    let _ = font_id;
                    found_font = true;
                }
            }
            assert!(found_font);
        });
    }

    #[test]
    fn compiles_real_world_agent_typst_tables_and_prose_hazards() {
        let catalog = TypstFontCatalog::base();
        let source = "\
Right, it didn't fire. It was cancelled at 04:15:58, the moment your “how did you set the timer?” message arrived. The log says `Timer cancelled: context done.`

= Gemini has reset

I checked manually:

#table(columns: 3,
[Group], [_5-hour limit_], [_Weekly limit_],
[Gemini], [_100% left_, next reset 09:31], [56% left, resets Thu Nov 20, 18:31],
[Claude / GPT], [70% left, next reset 09:05], [60% left, resets Wed Nov 19, 20:00],
)

The Claude/GPT weekly quota has kept dropping fast: from $72 to $60 in about 25 minutes ($100 cap).
See @aaro, PR #1234, C#, #[gpui::test], user@example.com, or type @ to include context.

#table(columns: 2,
[1) Unmatched paren :(], [PR #42 & @aaro & **bold**],
)";
        let segment =
            PreparedTypstSegment::new(source, 0..source.len(), &HashMap::default(), catalog);
        let layout = segment.layout_for_style(&TypstRenderStyle {
            page_width_pt: Some(520.0),
            ..TypstRenderStyle::default()
        });
        let rendered = layout.rendered_text();

        assert!(
            !rendered.contains("#table"),
            "expected #table to render natively instead of plain-text fallback, got {rendered:?}"
        );
        assert!(
            !rendered.contains("= Gemini has reset"),
            "expected heading to render natively instead of plain-text fallback, got {rendered:?}"
        );
        assert!(rendered.contains("Gemini has reset"));
        assert!(rendered.contains("5-hour limit"));
        assert!(rendered.contains("@aaro"));
        assert!(rendered.contains("#1234"));
        assert!(rendered.contains("$72"));
        assert!(rendered.contains("$60"));
        assert!(rendered.contains("$100"));
        assert!(rendered.contains("#42"));
    }

    #[test]
    fn compiles_legacy_markdown_headings_lists_and_rules_without_fallback() {
        let catalog = TypstFontCatalog::base();
        let source = "\
### Quota Limits
- **Gemini Models**
  *(Models within this group: Gemini 4 Carbon, Gemini 4 Argon)*
  - **Weekly Limit Remaining:** 56% remaining
* Bullet item with leading star
---
After rule and math $2x + 1 = 5$.";
        let segment =
            PreparedTypstSegment::new(source, 0..source.len(), &HashMap::default(), catalog);
        let layout = segment.layout_for_style(&TypstRenderStyle {
            page_width_pt: Some(520.0),
            ..TypstRenderStyle::default()
        });
        let rendered = layout.rendered_text();

        assert!(!rendered.contains("###"));
        assert!(!rendered.contains("**Gemini"));
        assert!(rendered.contains("Quota Limits"));
        assert!(rendered.contains("Gemini Models"));
        assert!(rendered.contains("Bullet item with leading star"));
    }

    struct LocalFontsAssetSource(std::path::PathBuf);

    impl gpui::AssetSource for LocalFontsAssetSource {
        fn load(&self, path: &str) -> anyhow::Result<Option<std::borrow::Cow<'static, [u8]>>> {
            let full = self.0.join(path);
            match std::fs::read(full) {
                Ok(bytes) => Ok(Some(std::borrow::Cow::Owned(bytes))),
                Err(_) => Ok(None),
            }
        }

        fn list(&self, path: &str) -> anyhow::Result<Vec<gpui::SharedString>> {
            let mut results = Vec::new();
            let root = self.0.join(path);
            fn walk(
                base: &std::path::Path,
                dir: &std::path::Path,
                out: &mut Vec<gpui::SharedString>,
            ) {
                let Ok(entries) = std::fs::read_dir(dir) else {
                    return;
                };
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        walk(base, &p, out);
                    } else if let Ok(rel) = p.strip_prefix(base) {
                        out.push(gpui::SharedString::from(
                            rel.to_string_lossy().replace('\\', "/"),
                        ));
                    }
                }
            }
            walk(&self.0, &root, &mut results);
            Ok(results)
        }
    }

    fn collect_text_items<'a>(
        frame: &'a typst::layout::Frame,
        out: &mut Vec<&'a typst::text::TextItem>,
    ) {
        for (_, item) in frame.items() {
            match item {
                typst::layout::FrameItem::Text(text_item) => out.push(text_item),
                typst::layout::FrameItem::Group(group) => collect_text_items(&group.frame, out),
                _ => {}
            }
        }
    }

    fn collect_shapes<'a>(
        frame: &'a typst::layout::Frame,
        parent_offset: typst::layout::Point,
        out: &mut Vec<(typst::layout::Point, &'a typst::visualize::Shape)>,
    ) {
        for (pos, item) in frame.items() {
            let abs_pos =
                typst::layout::Point::new(parent_offset.x + pos.x, parent_offset.y + pos.y);
            match item {
                typst::layout::FrameItem::Shape(shape, _) => out.push((abs_pos, shape)),
                typst::layout::FrameItem::Group(group) => {
                    collect_shapes(&group.frame, abs_pos, out)
                }
                _ => {}
            }
        }
    }

    #[test]
    fn resolves_ibm_plex_semibold_for_bold_and_headings_and_aligns_inline_code_chips_like_markdown()
    {
        let assets_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let asset_source = LocalFontsAssetSource(assets_dir);
        let catalog = Arc::new(TypstFontCatalog::build(Some(&asset_source)));

        let style = TypstRenderStyle {
            base_font_size_pt: 22.0,
            code_font_size_pt: 18.0,
            line_height_pt: 28.6,
            paragraph_spacing_pt: 8.0,
            heading_font_sizes_pt: [26.8, 25.1, 23.5, 22.0, 20.9, 19.8],
            page_width_pt: Some(640.0),
            ..TypstRenderStyle::default()
        };

        let raw = "== HeadingTitle\n\nPlainWord *BoldWord `BoldCode`* `InlineCode` and ~\\$8.50 with ~~OldText~~.";
        let (normalized, _) = preprocess_typst_segment(raw, 0, &HashMap::default());
        let world = ZedTypstWorld::new(&style.build_preamble(), &normalized, catalog.clone())
            .expect("world creation");
        let doc = typst::compile::<typst_layout::PagedDocument>(&world)
            .output
            .expect("typst compilation succeeds");

        let mut text_items = Vec::new();
        collect_text_items(&doc.pages()[0].frame, &mut text_items);

        let heading_item = text_items
            .iter()
            .find(|item| item.text.contains("HeadingTitle"))
            .expect("heading text item");
        assert!(
            heading_item.font.font().info().variant.weight.to_number() >= 600,
            "expected heading in IBM Plex Sans to use SemiBold (>=600), got {:?}",
            heading_item.font.font().info()
        );

        let plain_item = text_items
            .iter()
            .find(|item| item.text.contains("PlainWord"))
            .expect("plain text item");
        assert_eq!(
            plain_item.font.font().info().variant.weight.to_number(),
            400
        );

        let bold_item = text_items
            .iter()
            .find(|item| item.text.contains("BoldWord"))
            .expect("bold text item");
        assert!(
            bold_item.font.font().info().variant.weight.to_number() >= 600,
            "expected *BoldWord* in IBM Plex Sans to use SemiBold (>=600), got {:?}",
            bold_item.font.font().info()
        );

        let bold_code_item = text_items
            .iter()
            .find(|item| item.text.contains("BoldCode"))
            .expect("inline code inside bold");
        assert_eq!(
            bold_code_item.font.font().info().variant.weight.to_number(),
            400,
            "expected inline code inside *...* to stay regular weight (400) like Zed Markdown"
        );

        let code_item = text_items
            .iter()
            .find(|item| item.text.contains("InlineCode"))
            .expect("inline code text item");
        let code_pt = code_item.size.to_pt();
        assert!(
            (code_pt - 19.8).abs() < 0.05,
            "expected inline code size 19.8pt (0.90 * zed-ui-size), got {code_pt:.3}pt"
        );

        let mut shapes = Vec::new();
        collect_shapes(
            &doc.pages()[0].frame,
            typst::layout::Point::zero(),
            &mut shapes,
        );
        let mut extracted_chip_quads = 0usize;
        for (_, shape) in &shapes {
            if let typst::visualize::Geometry::Curve(curve) = &shape.geometry
                && let Some((bounds, corners)) = try_extract_rounded_rect_quad(curve)
            {
                assert!(
                    (corners.top_left - 4.0).abs() < 0.05,
                    "expected 4pt chip corner radius, got {corners:?}"
                );
                assert!(
                    (bounds.size.height - 20.0).abs() < 0.5,
                    "expected symmetric ~20.0pt chip height at 22pt prose, got {:.2}pt",
                    bounds.size.height
                );
                extracted_chip_quads += 1;
            }
        }
        assert!(
            extracted_chip_quads >= 2,
            "expected inline code #highlight shapes to extract cleanly as GPU SDF quads, got {extracted_chip_quads}"
        );

        let segment = PreparedTypstSegment::new(raw, 0..raw.len(), &HashMap::default(), catalog);
        let compiled = segment.layout_for_style(&style);
        assert!(
            compiled.rendered_text().contains("~$8.50"),
            "expected tilde before currency to be preserved instead of swallowed as nbsp, got {:?}",
            compiled.rendered_text()
        );
        assert!(
            !compiled.rendered_text().contains("~~"),
            "expected ~~OldText~~ to convert to #strike, got {:?}",
            compiled.rendered_text()
        );
        assert!(compiled.rendered_text().contains("OldText"));
    }

    #[test]
    fn live_user_preamble_overrides_style_without_stacking_and_falls_back_on_syntax_error() {
        let catalog = TypstFontCatalog::base();
        let raw = "Hello `code_span` world.\n\nSecond paragraph.";
        let segment =
            PreparedTypstSegment::new(raw, 0..raw.len(), &HashMap::default(), catalog.clone());

        let base_style = TypstRenderStyle {
            base_font_size_pt: 20.0,
            line_height_pt: 26.0,
            page_width_pt: Some(400.0),
            ..TypstRenderStyle::default()
        };
        let default_layout = segment.layout_for_style(&base_style);

        let mut custom_style = base_style.clone();
        custom_style.user_preamble = Some(gpui::SharedString::from(
            "#show raw.where(block: false): set text(size: 0.90 * zed-ui-size)\n#set par(spacing: 40pt)\n#set highlight(radius: 2pt, extent: 3pt)\n",
        ));
        let overridden_layout = segment.layout_for_style(&custom_style);
        assert!(
            overridden_layout.size().height > default_layout.size().height,
            "expected live user_preamble override to invalidate cache and increase height ({:?} vs {:?})",
            overridden_layout.size(),
            default_layout.size()
        );

        let (normalized, _) =
            preprocess_typst_segment("Only `one_chip` here.", 0, &HashMap::default());
        let custom_world =
            ZedTypstWorld::new(&custom_style.build_preamble(), &normalized, catalog).unwrap();
        let custom_doc = typst::compile::<typst_layout::PagedDocument>(&custom_world)
            .output
            .unwrap();
        let mut custom_text_items = Vec::new();
        collect_text_items(&custom_doc.pages()[0].frame, &mut custom_text_items);
        let custom_code_item = custom_text_items
            .iter()
            .find(|item| item.text.contains("one_chip"))
            .expect("inline code item in overridden doc");
        assert!(
            (custom_code_item.size.to_pt() - 18.0).abs() < 0.05,
            "expected user_preamble #show raw size override to resolve cleanly to 18.0pt without multiplying, got {:.3}pt",
            custom_code_item.size.to_pt()
        );
        let mut custom_shapes = Vec::new();
        collect_shapes(
            &custom_doc.pages()[0].frame,
            typst::layout::Point::zero(),
            &mut custom_shapes,
        );
        assert_eq!(
            custom_shapes.len(),
            1,
            "expected #set highlight override in typst.typ to replace chip style rather than stacking duplicate shapes"
        );
        if let typst::visualize::Geometry::Curve(curve) = &custom_shapes[0].1.geometry {
            let (_, corners) = try_extract_rounded_rect_quad(curve).expect("rounded rect chip");
            assert!(
                (corners.top_left - 2.0).abs() < 0.05,
                "expected overridden 2pt radius from user_preamble, got {corners:?}"
            );
        } else {
            panic!("expected rounded rect Curve for inline code chip");
        }

        let mut broken_style = base_style;
        broken_style.user_preamble = Some(gpui::SharedString::from(
            "#show raw.where(block: false): highlight.with(radius: \n",
        ));
        let recovered_layout = segment.layout_for_style(&broken_style);
        assert!(
            recovered_layout.rendered_text().contains("code_span"),
            "expected syntax error in user typst.typ to fall back cleanly to built-in preamble, got {:?}",
            recovered_layout.rendered_text()
        );
        assert_eq!(recovered_layout.size(), default_layout.size());
    }

    #[test]
    fn unwraps_backticked_typst_links_and_preserves_explicit_line_range_links() {
        let catalog = TypstFontCatalog::base();
        let style = TypstRenderStyle {
            page_width_pt: Some(640.0),
            ..TypstRenderStyle::default()
        };

        let source = "\
#table(
  columns: 3,
  [*Artifact / Crate*], [*Capabilities*], [*Gates*],
  [`#link(\"file:///workspace/crates/crate-wire/src/crate_wire.rs\")[crate-wire]` & #link(\"file:///workspace/crates/crate-crypto/src/crate_crypto.rs#L10-L25\")[`crate_crypto.rs`]],
  [64 B `#[repr(C)]` Pod header, `$Delta^2 x / Delta t^2$` ($Delta^2 x / Delta t^2$)],
  [Doc placeholder `#link(\"https://...\")[label]` stays literal code],
)";

        let crypto_tick_start = source
            .find("`crate_crypto.rs`")
            .expect("inline code inside explicit link");
        let crypto_tick_end = crypto_tick_start + "`crate_crypto.rs`".len();

        let extracted_spans = extract_inline_code_spans(source, 0);
        assert!(
            !extracted_spans
                .iter()
                .any(|span| span.full_range == (crypto_tick_start..crypto_tick_end)),
            "expected extract_inline_code_spans to skip inline code already inside #link(...)"
        );

        let mut inline_code_links: HashMap<Range<usize>, gpui::SharedString> = HashMap::default();
        inline_code_links.insert(
            crypto_tick_start..crypto_tick_end,
            gpui::SharedString::from("file:///workspace/crates/crate-crypto/src/crate_crypto.rs"),
        );

        let (normalized, _) = preprocess_typst_segment(source, 0, &inline_code_links);
        let world = ZedTypstWorld::new(&style.build_preamble(), &normalized, catalog.clone())
            .expect("world creation");
        assert!(
            typst::compile::<typst_layout::PagedDocument>(&world)
                .output
                .is_ok(),
            "expected table with unwrapped links and explicit line-range link to compile directly: {normalized}"
        );

        let segment =
            PreparedTypstSegment::new(source, 0..source.len(), &inline_code_links, catalog);
        let layout = segment.layout_for_style(&style);
        let rendered = layout.rendered_text();

        assert!(
            !rendered.contains("#link(\"file:///workspace"),
            "expected backtick-wrapped real #link(...) to unwrap into a clickable link, got {rendered:?}"
        );
        assert!(
            rendered.contains("#link(\"https://...\")"),
            "expected documentation placeholder `#link(\"https://...\")[label]` to remain literal code, got {rendered:?}"
        );

        let link_urls: Vec<&str> = layout
            .links()
            .iter()
            .map(|region| region.destination_url.as_ref())
            .collect();
        assert!(
            link_urls.contains(&"file:///workspace/crates/crate-wire/src/crate_wire.rs"),
            "expected unwrapped crate-wire link destination in {link_urls:?}"
        );
        assert!(
            link_urls
                .contains(&"file:///workspace/crates/crate-crypto/src/crate_crypto.rs#L10-L25"),
            "expected explicit #L10-L25 link destination to survive without inline_code_links clobbering, got {link_urls:?}"
        );
        assert!(
            !link_urls.contains(&"file:///workspace/crates/crate-crypto/src/crate_crypto.rs"),
            "expected inline_code_links not to double-wrap `#link(...)[`crate_crypto.rs`]`, got {link_urls:?}"
        );
    }

    #[test]
    fn compiles_all_real_world_llm_typst_syntax_hazards_without_fallback() {
        let catalog = TypstFontCatalog::base();
        let style = TypstRenderStyle {
            page_width_pt: Some(640.0),
            ..TypstRenderStyle::default()
        };

        let source = "\
= Section Intro

#figure([Box], caption: [Flow]) <fig-flow>

See @fig-flow for `<timer_notification>` (<timer_notification>), <2% of headset owners, \"<11 ms reflex\", and <4 px column <-> sync.

+ *Mode 1 $leftrightarrow$ 2 & stripped LaTeX symbols:* $x leq y geq z neq 0$, $a pm b propto infty$.
+ *Nested raw ticks:* pretty-printed ` ```json {\"ok\": true} ``` ` code block and `` `double_tick` ``.
+ *Underscores & brackets:* #link(\"file:///workspace/src/parity.py\")[_parity_cancel], __init__, and [unclosed *star inside bracket].
+ * Coding-agent \"Stop-and-Ask\" triggers in `AGENTS.md`*:
  - Hard-requiring agents to *stop and ask you* before changing schemas.
+ * stationary Datum Rail = ATW Horizon Invariant:* the top horizontal bar *never moves or tilts*—mirroring 2 * 3 and width*height, while JSON * strictly at the outer HTTP edge* stays clean.
+ *Stray backtick math closer & mixed currency:* billing window $<= 5\"m\"`, `+ 90s` grace, $0 egress with $O(1)$ lookup at $0.015/GB ($/GB) and $1,500–$3,000.
+ *URLs & comment tokens:* Visit https://zed.dev/docs or file:///tmp/report.txt and never trip on bare // or /* in prose.

| Gate | Status |
| :--- | :---: |
| `crate-wire` | Passed |
";

        let (normalized, _) = preprocess_typst_segment(source, 0, &HashMap::default());
        let world = ZedTypstWorld::new(&style.build_preamble(), &normalized, catalog.clone())
            .expect("world creation");
        let compiled = typst::compile::<typst_layout::PagedDocument>(&world);
        assert!(
            compiled.output.is_ok(),
            "expected zero Typst compile errors without fallback: {:?}\nnormalized:\n{normalized}",
            compiled.output.err()
        );

        let segment =
            PreparedTypstSegment::new(source, 0..source.len(), &HashMap::default(), catalog);
        let layout = segment.layout_for_style(&style);
        let rendered = layout.rendered_text();

        assert!(rendered.contains("<2% of headset owners"));
        assert!(rendered.contains("<11 ms reflex"));
        assert!(
            rendered.contains('↔'),
            "expected $leftrightarrow$ arrow in {rendered:?}"
        );
        assert!(rendered.contains("_parity_cancel"));
        assert!(rendered.contains("stop and ask you"));
        assert!(rendered.contains("never moves or tilts"));
        assert!(rendered.contains("$0 egress"));
        assert!(rendered.contains("crate-wire"));
        assert!(rendered.contains("Passed"));
        assert!(
            !rendered.contains("| :--- |"),
            "expected Markdown pipe table to convert to native #table, got {rendered:?}"
        );

        let escaped = escape_typst_plain_text("file:///tmp/a//b/*c*/");
        let fallback_world =
            ZedTypstWorld::new(&style.build_preamble(), &escaped, TypstFontCatalog::base())
                .expect("fallback world");
        let fallback_doc = typst::compile::<typst_layout::PagedDocument>(&fallback_world)
            .output
            .expect("escaped plain-text fallback compiles");
        let mut fallback_items = Vec::new();
        collect_text_items(&fallback_doc.pages()[0].frame, &mut fallback_items);
        let fallback_rendered: String = fallback_items
            .iter()
            .map(|item| item.text.as_str())
            .collect();
        assert_eq!(fallback_rendered, "file:///tmp/a//b/*c*/");
    }

    #[test]
    fn compiles_digit_led_degree_math_inside_tables_and_prose() {
        let source = "\
= Why It Generalizes: Foundation Priors + Per-Scene Inverse Graphics

1. *Test-time inverse-graphics optimization:*
   - Solver: $ min_theta sum_j w_j norm(Pi_K (\"FK\"_j (theta_t)) - x_(t, j))^2 + lambda_\"bone\" norm(Delta L)^2 $

= Where Iterating on One Case _Can_ Still Overfit

Even without training weights, a 2D shoulder-width ratio heuristic mistook crossed arms for a $135 degree$ back-spin.

#table(
  columns: 2,
  [*Guardrail*], [*How It Prevents Single-Case Overfitting*],
  [*3-Domain Inner Loop*], [Every iteration improves #link(\"file:///tmp/09_solo_dance.mp4\")[`09_solo_dance.mp4`] at $+1.0$.],
  [*Off-Axis 3D Anti-Cheat*], [`eval_recreation.py` scores both `Source Camera` *and* $plus.minus 45 degree$ and $90 degree$ orbited views.],
)

= Live Parallel Status

All three background engineering lanes (#link(\"file:///tmp/demo_voice_ai.rs#L151-L176\")[`ExpressionWeights`]) are running at `90 Hz`.";

        let diags = validate_typst_document(source);
        assert!(
            diags.is_empty(),
            "expected zero diagnostics on digit-led degree math + #table, got: {diags:?}"
        );

        let catalog = TypstFontCatalog::base();
        let segment =
            PreparedTypstSegment::new(source, 0..source.len(), &HashMap::default(), catalog);
        let layout = segment.layout_for_style(&TypstRenderStyle {
            page_width_pt: Some(640.0),
            ..TypstRenderStyle::default()
        });
        let rendered = layout.rendered_text();
        assert!(
            rendered.contains("135°"),
            "expected 135° in rendered output, got {rendered:?}"
        );
        assert!(
            rendered.contains("90°"),
            "expected 90° in rendered output, got {rendered:?}"
        );
        assert!(
            !rendered.contains("#table("),
            "expected #table(...) to render natively instead of plain text, got {rendered:?}"
        );
        assert_eq!(layout.links().len(), 2);
    }

    #[test]
    fn isolates_mid_document_table_syntax_errors_to_offending_block() {
        let source = "\
= Valid Intro Heading

Intro math $ x_i <= y_i $ and #link(\"file:///tmp/intro.rs\")[`intro.rs`].

#table(
  columns: 2,
  [*Header A*], [*Header B*],
  [#nonexistent_typst_fn()], [Broken cell],
)

= Valid Trailing Section

Trailing #link(\"file:///tmp/trailing.rs\")[`trailing.rs`] and *bold status* still render.";

        let diags = validate_typst_document(source);
        assert!(
            !diags.is_empty(),
            "strict validator must report #nonexistent_typst_fn()"
        );

        let catalog = TypstFontCatalog::base();
        let segment =
            PreparedTypstSegment::new(source, 0..source.len(), &HashMap::default(), catalog);
        let layout = segment.layout_for_style(&TypstRenderStyle {
            page_width_pt: Some(640.0),
            ..TypstRenderStyle::default()
        });
        let rendered = layout.rendered_text();
        assert!(
            !rendered.contains("= Valid Intro Heading"),
            "intro heading must remain rich Typst instead of escaped '= ', got {rendered:?}"
        );
        assert!(
            !rendered.contains("= Valid Trailing Section"),
            "trailing heading must remain rich Typst instead of escaped '= ', got {rendered:?}"
        );
        assert!(
            rendered.contains("#nonexistent_typst_fn()"),
            "broken table block should fall back cleanly to plain text, got {rendered:?}"
        );
        let link_urls: Vec<&str> = layout
            .links()
            .iter()
            .map(|link| link.destination_url.as_ref())
            .collect();
        assert_eq!(
            link_urls,
            vec!["file:///tmp/intro.rs", "file:///tmp/trailing.rs"]
        );
    }

    #[test]
    fn strict_validator_catches_unclosed_delimiters_and_maps_line_numbers() {
        let valid_doc = "= Clean Output\n\nMath $2 times 25 = 50$ and prose $100.\n\n```rust\nfn broken_rust_inside_fence( {\n```\n";
        assert!(validate_typst_document(valid_doc).is_empty());

        let unclosed_table = "= Heading\n\nParagraph.\n\n#table(\n  columns: 2,\n  [A], [B]\n";
        let diags = validate_typst_document(unclosed_table);
        assert!(
            !diags.is_empty(),
            "expected strict validator to catch unclosed #table("
        );
        let formatted = format_typst_diagnostics(&diags);
        assert!(formatted.contains("Line "), "got formatted: {formatted}");

        let bad_math = "= Heading\n\nInline $1 + unknown_symbol_xyz$ fails.";
        let math_diags = validate_typst_document(bad_math);
        assert_eq!(math_diags.len(), 1);
        assert_eq!(math_diags[0].line, 3);
        assert!(math_diags[0].message.contains("unknown variable"));

        let unclosed_fence = "= Heading\n\n```rust\nlet x = 1;\n";
        let fence_diags = validate_typst_document(unclosed_fence);
        assert_eq!(fence_diags[0].line, 3);
        assert!(
            fence_diags[0]
                .message
                .contains("unclosed fenced code block")
        );
    }

    #[test]
    fn renders_truncated_thinking_traces_math_backticks_and_markdown_lists_cleanly() {
        let catalog = TypstFontCatalog::base();
        let style = TypstRenderStyle {
            page_width_pt: Some(640.0),
            ..TypstRenderStyle::default()
        };

        // 1) Screenshot #1 (`STEP 8535`): LaTeX `$$ ... \text{fg_mask} ... $$` immediately
        //    followed by indented Markdown bullets + `**Step 2.2...**` without blank line.
        let step_8535 = "\
$$ \\min_{Z(u, v)} \\sum_{(u, v) \\in \\text{fg_mask}} || \\nabla Z(u, v) - n(u, v) ||^2 + \\lambda || Z(u, v) - d(u, v) ||^2 $$
     - where:
       - `Z(u, v)` is the final *metric* 3D surface depth to be solved
       - `\\lambda` is the data weight (e.g. `\\lambda = 100`, for `depth` data *much* more reliable than the normals)
     - **Step 2.2 — Screened Depth-Map & Normal Fusion:**
       - The **front view depth map is reliable only in visible pixels** that are *not* obscured by clothing.";

        let (norm_8535, _) = preprocess_typst_segment(step_8535, 0, &HashMap::default());
        let world_8535 = ZedTypstWorld::new(&style.build_preamble(), &norm_8535, catalog.clone())
            .expect("world 8535");
        assert!(
            typst::compile::<typst_layout::PagedDocument>(&world_8535)
                .output
                .is_ok(),
            "expected STEP 8535 math + list to compile cleanly without fallback:\n{norm_8535}"
        );
        let seg_8535 = PreparedTypstSegment::new(
            step_8535,
            0..step_8535.len(),
            &HashMap::default(),
            catalog.clone(),
        );
        let layout_8535 = seg_8535.layout_for_style(&style);
        let rendered_8535 = layout_8535.rendered_text();
        assert!(
            !rendered_8535.contains("$$"),
            "expected display math instead of raw $$, got {rendered_8535:?}"
        );
        assert!(
            !rendered_8535.contains("**Step 2.2"),
            "expected **Step 2.2...** to render as bold rather than literal **, got {rendered_8535:?}"
        );
        assert!(
            !rendered_8535.contains("`Z(u, v)`"),
            "expected `Z(u, v)` to render as inline code rather than literal backticks, got {rendered_8535:?}"
        );
        assert!(
            !rendered_8535.contains("\\sum") && !rendered_8535.contains("\\text"),
            "expected STEP 8535 LaTeX equation to render via mitex shims rather than quoted fallback, got {rendered_8535:?}"
        );

        // 2) Screenshot #2 (`STEP 8551`): Truncated orphan backticks must never invert
        //    inline code vs prose or leak across paragraph breaks.
        let step_8551 = "\
` and `tracks` directly into the function call at `L4867`. No unnecessary data movement, no extra memory allocations. Clean and efficient.

Initial hypothesis: The data flow to `solve_reprojection_locked_trajectory` is optimized by passing only the necessary data.

The data flow confirmation reveals that `_frames=work_frames` and `all_fg_masks=[...]` are passed directly into the function call.

Marcus` and `Elena`
-46d7-4638-b784-0a612574e073`) with `cargo test`
3`** for `Hair`
sessionId=1612716183908852358` (`match_fnv=True`)
`capsules: Vec<SandboxedCapsule`.`";

        let spans_8551 = extract_inline_code_spans(step_8551, 0);
        let span_texts: Vec<&str> = spans_8551.iter().map(|s| s.text.as_ref()).collect();
        assert!(
            span_texts.contains(&"tracks")
                && span_texts.contains(&"L4867")
                && span_texts.contains(&"solve_reprojection_locked_trajectory")
                && span_texts.contains(&"_frames=work_frames")
                && span_texts.contains(&"all_fg_masks=[...]")
                && span_texts.contains(&"Elena")
                && span_texts.contains(&"cargo test")
                && span_texts.contains(&"Hair")
                && span_texts.contains(&"match_fnv=True")
                && span_texts.contains(&"capsules: Vec<SandboxedCapsule"),
            "expected true code identifiers (not inverted prose!) in extracted inline code spans, got {span_texts:?}"
        );
        assert!(
            !span_texts
                .iter()
                .any(|txt| txt.contains("directly into the function call")),
            "prose between `tracks` and `L4867` must NOT flip into inline code: {span_texts:?}"
        );

        let (norm_8551, _) = preprocess_typst_segment(step_8551, 0, &HashMap::default());
        let world_8551 = ZedTypstWorld::new(&style.build_preamble(), &norm_8551, catalog.clone())
            .expect("world 8551");
        assert!(
            typst::compile::<typst_layout::PagedDocument>(&world_8551)
                .output
                .is_ok(),
            "expected STEP 8551 to compile cleanly:\n{norm_8551}"
        );

        // 3) Screenshot #3 (`STEP 8563`): Truncated trailing `**` (`\`full_res_seg\`):**`)
        //    and Markdown `* *italic*` / `* **bold**` bullets.
        let step_8563 = "\
`full_res_seg`):**
  - Each `part_surfel` observes a color from `full_res_rgb` that is strongly biased by the observed mode of `full_res_seg`.
  - **Source 2 — `Zero123++` Multi-View & Multi-Frame (`tiles_rgb`):**
    - Each `part_surfel` observes a color from the `Zero123++` tiles across all viewpoints.
      * *This preserves details like stripes, logos, ties, florals, bangs, and laces across frames in the model.*
      * **Fast path:** tiles handle cross-frame texture consistency.";

        let (norm_8563, _) = preprocess_typst_segment(step_8563, 0, &HashMap::default());
        let world_8563 = ZedTypstWorld::new(&style.build_preamble(), &norm_8563, catalog.clone())
            .expect("world 8563");
        assert!(
            typst::compile::<typst_layout::PagedDocument>(&world_8563)
                .output
                .is_ok(),
            "expected STEP 8563 unmatched ** + nested bullets to compile cleanly:\n{norm_8563}"
        );
        let seg_8563 =
            PreparedTypstSegment::new(step_8563, 0..step_8563.len(), &HashMap::default(), catalog);
        let layout_8563 = seg_8563.layout_for_style(&style);
        let rendered_8563 = layout_8563.rendered_text();
        assert!(
            !rendered_8563.contains("**Source 2") && !rendered_8563.contains("`part_surfel`"),
            "expected rich Typst rendering instead of plain-text fallback on STEP 8563, got {rendered_8563:?}"
        );
    }

    #[test]
    fn renders_verbatim_subagent_architect_ruling_without_math_or_paragraph_fallback() {
        let catalog = TypstFontCatalog::base();
        let style = TypstRenderStyle {
            page_width_pt: Some(680.0),
            ..TypstRenderStyle::default()
        };

        let source = r#"= Post-Fail Chief Architect Ruling — `stage3` (`UPSTREAM_DATA_DOMAIN_FIX`)

== 1. Exact Mathematical Diagnosis of the `gsplat_360` vs `profile_90deg_iou` Scissors

Cross-checking the 7-arm factor-isolation ablation, the exported camera telemetry, the `180°` `MHR` silhouette overlays (#link("file:///tmp/holdout_28287_mhr_gate_audit.png")[holdout_28287_mhr_gate_audit.png], #link("file:///tmp/man5050_mhr_gate_audit.png")[man5050_mhr_gate_audit.png]), all 12 `1:1` `S3 Delit` renders, and live code in #link("file:///tmp/stage3_humanorbit_360.py")[stage3_humanorbit_360.py] resolves every number cleanly:

1. *Falsification of naive `R_aim` blame:* Comparing `F0` vs `F1` and `F3` vs `F6` proves `R_aim` in `smooth_close_vggt_orbit_init` (#link("file:///tmp/stage3_humanorbit_360.py#L1755-L1774")[stage3_humanorbit_360.py:1755-1774]) *improves* both `gsplat_360` ($+1.04$ to $+1.72\text{ dB}$) and `profile_90deg_iou` ($+0.022$ to $+0.058$; without `R_aim`, `man5050` `pos90_iou` collapses to $0.7574$ because linear loop-gap subtraction shifts late-orbit camera centers by up to $92.2\text{ mm}$ without updating `r_v`). Keep `R_aim` enabled.

2. *Root Cause A — `326–498 mm` pre-BA front-to-back camera-distance eccentricity under constant `K_ho`:*
   In #link("file:///tmp/stage3_humanorbit_360.py#L1724-L1750")[stage3_humanorbit_360.py:1724-1750], after `c_scaled = hc + (c_v - hc) * (fx_med / fxs[vi])`, the 5-tap local filter `r_sm` attenuates the $k = 1$ first circular harmonic $r(\theta) = R_0 + a_1 \cos\theta + b_1 \sin\theta$ on a 40-view ring ($\Delta\theta = 9^\circ$) by only $1 - (0.5 + 0.5\cos 9^\circ)^2 = 1.2\%$. Because $\langle (c - \text{hc}) \cdot u_{\text{front}} \rangle = a_1 / 2$, the measured `mean(cs[1:] - hc)` values prove massive VGGT rear-hair radial drift:
   - `man5050`: `Front` $= -124.6\text{ mm} => a_1 = -249.2\text{ mm} => r(180^\circ) - r(0^\circ) = +498.4\text{ mm}$ (`gsplat_360 = 24.015 dB`, `worst_vi = 21` at $+180^\circ$).
   - `holdout_28287`: `Front` $= -81.5\text{ mm} => a_1 = -163.0\text{ mm} => r(180^\circ) - r(0^\circ) = +326.0\text{ mm}$ (`gsplat_360 = 23.419 dB`, `worst_vi = 19` at $+162^\circ$).
   - `holdout_4859`: `Front` $= -46.4\text{ mm} => +185.6\text{ mm}$ (`gsplat_360 = 25.742 dB`, down $-1.48\text{ dB}$ vs A7c).
   - `mixkit`: `Front` $= -15.6\text{ mm} => +62.4\text{ mm}$ (`gsplat_360 = 25.584 dB`, `profile_90deg_iou = 0.9816`).
   In Row 1 Column 4 (`f42`, $180^\circ$) of both #link("file:///tmp/holdout_28287_mhr_gate_audit.png")[holdout_28287_mhr_gate_audit.png] and #link("file:///tmp/man5050_mhr_gate_audit.png")[man5050_mhr_gate_audit.png], that $+326$ to $+498\text{ mm}$ rear camera distance under constant `fx_ho` visibly shrinks `MHR`'s cyan skull and ear contours to $approx 72\text{–}80\%$ of the real $180^\circ$ head width and skews `atan2(c_v - hc)` on `man5050` so `f64` ($-72^\circ$ nominal frame) evaluates as $-86^\circ$ (`pos90_iou = 0.8756` vs `neg90_iou = 0.9299`).

3. *Root Cause B — Uncoupled `(dc_rest, rv_rest)` BA gauge projection (#link("file:///tmp/stage3_humanorbit_360.py#L2406-L2428")[stage3_humanorbit_360.py:2406-2428]):*
   Comparing `F4` vs `F5` ($-3.40$ to $-3.50\text{ dB}$) and `F2` vs `F0` ($-2.03$ to $-2.18\text{ dB}$) proves $90\text{–}96\%$ of the `gsplat_360` loss comes from zeroing `mean(dc_rest)` while decoupling `dc_rest` from optical-axis re-aiming. Under linearized pinhole projection around `hc`:
   $ delta theta_("hc", i) = "rv"_(perp, i) - (p_("hc", i) times (R_i "dc"_i)) / norm(p_("hc", i))^2 $
   - Moving $c_i -> c_i + Delta_c$ with $"rv"_i = 0$ (`F2_no_dc_sim3`) translates the 3D optical-axis intersection away from `hc` (`man5050` `90IoU` drops $0.9052 -> 0.8574$).
   - Freezing $\text{mean}("dc"_"rest") = 0$ (`F0_a8_full`) locks `hc` intersection (`4/4` `90IoU >= 0.903`) but traps the ring at $r(180^\circ) - r(0^\circ) = 326\text{–}498\text{ mm}$ (`gsplat_360` drops $2.0\text{–}2.5\text{ dB}$).
   - Coupling $c_("ho", i) = c_("ring", i) + "dc"_"rest",i$ with exact minimal-angle `SO(3)` optical-axis re-aim $R_"reaim" (c_("ring", i) -> c_("ho", i), "head_c_t")$ makes $delta theta_("hc", i) == 0$ *identically* for every `"dc"_"rest"$ (including $\text{mean}("dc"_"rest") != 0$), locking `head_c_t` at $0.000\text{ px}$ drift across all 39 views while freeing $k = 1$ front-to-back/lateral radial centering (removing only the 4 `head_c_t`-centered scale + rotation modes owned by `ring_log_s` and `ring_rv`).

4. *Exact `SO(3)` extrinsics & `1:1` `S3 Delit` topological hygiene:*
   - `_run_remote_vggt_dense` (#link("file:///tmp/stage3_humanorbit_360.py#L1177-L1180")[stage3_humanorbit_360.py:1177-1180]) ran `pose_encoding_to_extri_intri` under `bfloat16` autocast, leaving $\norm(R R^T - I)_max = 1.03 times 10^(-2)$ and $\det(R) != 1$ in `transform_vggt_ext_to_mhr` (#link("file:///tmp/stage3_humanorbit_360.py#L1359-L1370")[stage3_humanorbit_360.py:1359-1370]).
   - Symmetric `1:1` audit of #link("file:///tmp/28287.png")[28287 stage3_view_180.png] and #link("file:///tmp/mixkit.png")[mixkit stage3_view_270.png] shows 1-px `nape_drip` pinholes (#link("file:///tmp/stage3_humanorbit_360.py#L3490")[stage3_humanorbit_360.py:3490]).

== 2. Binding Single-Wave Execution Plan (Zero Stage-4 Edits, Zero Magic Constants)

1. *Exact `SO(3)` VGGT camera conversion (`transform_vggt_ext_to_mhr`):* Recover `c_vg = -np.linalg.solve(r_v_raw, t_v_raw)` in `float64` before SVD-projecting `r_v_raw` and `r_m` onto `SO(3)` ($\det = +1$, $\norm(R R^T - I)_max < 10^(-14)$).
2. *Constant-radius loop-closed pre-BA turntable init (`smooth_close_vggt_orbit_init`):* Close the open-loop wrap gap on the unit direction vectors $u_"dir"[vi] = (c_v[vi] - "hc") / norm(c_v[vi] - "hc")$ (preserving conical elevation pitch with $0.000\text{ mm}$ wrap gap), set $c_"final"[vi] = "hc" + r_0 u_"closed"[vi]$ at the Frame-0 `MHR`-calibrated constant turntable radius $r_0 = norm(c_"scaled"[0] - "hc")$, and apply exact `SO(3)` `R_aim` to `hc_target_rays[vi]`.
3. *Aim-coupled BA gauge closure (`solve_mhr_anchored_3dgs_ba_cameras._get_cams`):* Project `raw_dc_rest` orthogonal *only* to the 4 `head_c_t`-centered similarity modes (`1-DOF` radial scale along $c_"ring"[1:] - "head_c_t"$ + `3-DOF` rotation $omega times (c_"ring"[1:] - "head_c_t")$), form $c_"ho" = c_"ring" + [0, "dc"_"rest"]$, apply differentiable minimal-angle `SO(3)` re-aim $r_"aimed" = R_"reaim" (c_"ring", c_"ho", "head_c_t") R_"ring_cam"$, and apply `project_rv_gauge_orthogonal(raw_rv_rest, r_aimed[1:], c_ho[1:], head_c_t)`.
4. *Verification Gate:* Pass `./scripts/pycheck.sh --strict` $->$ verify `4/4` `local_gate_pass` + $180^\circ$ `MHR` contour scale parity."#;

        let (normalized, _) = preprocess_typst_segment(source, 0, &HashMap::default());
        let world = ZedTypstWorld::new(&style.build_preamble(), &normalized, catalog.clone())
            .expect("world creation");
        let compiled = typst::compile::<typst_layout::PagedDocument>(&world);
        assert!(
            compiled.output.is_ok(),
            "expected full subagent architect ruling to compile in one pass without fallback, errors: {:?}\nnormalized:\n{normalized}",
            compiled.output.err().map(|errs| errs
                .into_iter()
                .map(|d| d.message.to_string())
                .collect::<Vec<_>>())
        );

        let segment =
            PreparedTypstSegment::new(source, 0..source.len(), &HashMap::default(), catalog);
        let layout = segment.layout_for_style(&style);
        let rendered = layout.rendered_text();

        for forbidden in [
            "*Falsification",
            "*Root Cause",
            "*Constant-radius",
            "#link(",
            "`F0`",
            "\\text",
            "\\langle",
            "\\rangle",
            "\\cdot",
            "\\norm",
            "\\det",
            "\\circ",
            "\\%",
            "text{",
        ] {
            assert!(
                !rendered.contains(forbidden),
                "expected rendered output not to contain raw/fallback token {forbidden:?}, got:\n{rendered}"
            );
        }

        for expected in [
            "+1.72 dB",
            "92.2 mm",
            "90–96%",
            "2.0–2.5 dB",
            "0.000 px",
            "0.000 mm",
            "≈ 72–80%",
            "⟨",
            "⟩",
            "·",
            "⇒",
            "°",
            "≠ 1",
            "× 10",
            "‖",
            "det(",
            "mean(",
        ] {
            assert!(
                rendered.contains(expected),
                "expected rendered output to contain {expected:?}, got:\n{rendered}"
            );
        }

        assert_eq!(
            layout.links().len(),
            13,
            "expected all 13 file:// links to survive compilation"
        );

        let bullet3 = r#"   - Coupling $c_("ho", i) = c_("ring", i) + "dc"_"rest",i$ with `SO(3)` for every `"dc"_"rest"$ (including $\text{mean}("dc"_"rest") != 0$), locking `head_c_t` at $0.000\text{ px}$ drift owned by `ring_log_s` and `ring_rv`."#;
        let inline_spans = extract_inline_code_spans(bullet3, 0);
        let span_texts: Vec<&str> = inline_spans.iter().map(|span| span.text.as_ref()).collect();
        assert_eq!(
            span_texts,
            vec!["SO(3)", "head_c_t", "ring_log_s", "ring_rv"]
        );
    }

    #[test]
    fn converts_mitex_latex_shims_and_typst_015_symbols_without_fallback() {
        let catalog = TypstFontCatalog::base();
        let preamble = TypstRenderStyle::default().build_preamble();

        let latex_cases = [
            r"\text{ mm}",
            r"0.000\text{ px}",
            r"+1.72\text{ dB}",
            r"90\text{–}96\%",
            r"\textbf{bold} + \textit{it} + \textrm{rm} + \textup{up} + \textsf{sf} + \texttt{tt} + \textmd{md} + \textnormal{norm}",
            r"\mathbf{v} + \boldsymbol{x} + \mathrm{d}x + \mathit{ab} + \mathsf{S} + \mathfrak{g} + \mathtt{T} + \mathcal{L}",
            r"\sqrt{x} + \sqrt[3]{x + 1}",
            r"\overbrace{a+b}^{n} + \underbrace{c+d}_{m}",
            r"\not= \operatorname{argmax}_x \operatorname*{argmin}_y",
            r"\overset{a}{b} + \underset{c}{d} + \stackrel{!}{=}",
            r"\dfrac{a}{b} + \cfrac{1}{2} + \tfrac{3}{4} + \dbinom{n}{k} + \tbinom{n}{k}",
            r"\boxed{x = 1} + \fbox{y} + \hbox{z}",
            r"\lvert x \rvert + \lVert y \rVert",
            r"\big( x \big) + \Big[ y \Big] + \bigg\{ z \bigg\} + \Bigg| w \Bigg|",
            r"a \! b \, c \: d \; e \quad f \qquad g",
            r"\phantom{x} + \hphantom{y} + \vphantom{z} + \smash{w}",
            r"\xcancel{a} + \bcancel{b}",
            r"\mathbin{+} \mathrel{=} \mathop{f} \mathord{x}",
            r"\bra{\psi} \ket{\phi} \braket{\psi | \phi}",
            r"a \equiv b \pmod{n} \quad c \pod{m}",
            r"{a \atop b} + \underbar{x} + \mathring{A} + \smallint f",
            r"a \thickapprox b \thicksim c + \varDelta + \varGamma + \varLambda + \varOmega + \varPhi + \varPi + \varPsi + \varSigma + \varTheta + \varUpsilon + \varXi",
            r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}",
            r"\begin{bmatrix} a \\ b \end{bmatrix}",
            r"\begin{Bmatrix} x \end{Bmatrix}",
            r"\begin{vmatrix} 1 & 0 \\ 0 & 1 \end{vmatrix}",
            r"\begin{Vmatrix} u & v \\ w & z \end{Vmatrix}",
            r"\begin{smallmatrix} 1 & 2 \\ 3 & 4 \end{smallmatrix}",
            r"\begin{aligned} a &= b \\ c &= d \end{aligned}",
            r"\begin{cases} x & x > 0 \\ -x & x \le 0 \end{cases}",
            r"\langle (c - \text{hc}) \cdot u_{\text{front}} \rangle = a_1 / 2",
            r"A \oplus B \ominus C \otimes D \odot E \bigoplus_i X_i \bigotimes_j Y_j \bigcap_k Z_k",
            r"\llbracket x \rrbracket + \mho + a \triangleleft b \trianglerighteq c",
        ];

        for latex in latex_cases {
            let converted = convert_math_to_typst(latex, false);
            assert!(
                !converted.contains("\\text")
                    && !converted.contains("\\begin")
                    && !converted.contains("\\langle")
                    && !converted.contains("\\oplus")
                    && !converted.contains("\\llbracket"),
                "expected LaTeX snippet {latex:?} to convert without quoted raw fallback, got {converted:?}"
            );
            let world =
                ZedTypstWorld::new(&preamble, &converted, catalog.clone()).expect("world creation");
            let compiled = typst::compile::<typst_layout::PagedDocument>(&world);
            assert!(
                compiled.output.is_ok(),
                "expected converted LaTeX {latex:?} => {converted:?} to compile cleanly, got errors: {:?}",
                compiled.output.err().map(|errs| errs
                    .into_iter()
                    .map(|d| d.message.to_string())
                    .collect::<Vec<_>>())
            );
        }
    }

    #[test]
    fn distinguishes_digit_led_latex_math_from_prose_currency_and_keeps_strict_validator_honest() {
        let catalog = TypstFontCatalog::base();
        let style = TypstRenderStyle::default();

        let math_prose = "Drift is $92.2\\text{ mm}$ ($90\\text{–}96\\%$, drop $2.0\\text{–}2.5\\text{ dB}$, error $0.000\\text{ px}$, product $3 \\times 4$).";
        let seg = PreparedTypstSegment::new(
            math_prose,
            0..math_prose.len(),
            &HashMap::default(),
            catalog.clone(),
        );
        let math_layout = seg.layout_for_style(&style);
        let rendered_math = math_layout.rendered_text();
        for expected in ["92.2 mm", "90–96%", "2.0–2.5 dB", "0.000 px", "3 × 4"] {
            assert!(
                rendered_math.contains(expected),
                "expected digit-led LaTeX math {expected:?} in {rendered_math:?}"
            );
        }
        assert!(
            !rendered_math.contains('$') && !rendered_math.contains("text{"),
            "expected no escaped currency dollar or eaten \\t in {rendered_math:?}"
        );

        let currency_prose =
            "Budget moved from $72 to $60 ($100 cap), ARR hit $5M at $10/mo, costs $100 to $200.";
        let currency_seg = PreparedTypstSegment::new(
            currency_prose,
            0..currency_prose.len(),
            &HashMap::default(),
            catalog,
        );
        let currency_layout = currency_seg.layout_for_style(&style);
        let rendered_currency = currency_layout.rendered_text();
        for expected in ["$72", "$60", "$100 cap", "$5M", "$10/mo", "$100 to $200"] {
            assert!(
                rendered_currency.contains(expected),
                "expected currency {expected:?} preserved in {rendered_currency:?}"
            );
        }

        let valid_mixed = "Check $\\langle a, b \\rangle = 0.000\\text{ mm}$ and $-124.6\\text{ mm} => a_1$ and $\\norm(R)_max = 10^(-2)$.";
        assert_eq!(
            validate_typst_document(valid_mixed),
            Vec::new(),
            "expected valid LaTeX and hybrid math to pass strict validation"
        );

        let bad_typst_ident = "Vector $u_\"dir\"[vi] = 0$.";
        let ident_diags = validate_typst_document(bad_typst_ident);
        assert!(
            ident_diags
                .iter()
                .any(|diag| diag.message.contains("unknown variable: vi")),
            "expected strict validator to report unknown variable `vi`, got {ident_diags:?}"
        );

        let bad_latex_cmd = "Broken $\\boguslatexmacro{x}$.";
        let latex_diags = validate_typst_document(bad_latex_cmd);
        assert!(
            !latex_diags.is_empty(),
            "expected strict validator not to mask unknown LaTeX command as quoted string"
        );
    }

    #[test]
    fn escapes_file_line_anchors_and_prose_hash_tokens_and_repairs_alphanumeric_math_idents() {
        let catalog = TypstFontCatalog::base();
        let style = TypstRenderStyle {
            page_width_pt: Some(680.0),
            ..TypstRenderStyle::default()
        };

        let anchors_and_prose = r#"= Heading

- See #link("file:///tmp/m1_hravatar_clean.py#L2839-L2876")[m1_hravatar_clean.py#L2839-L2876], #link("file:///tmp/m1_kernels.py#L1281")[m1_kernels.py#L1281], and #link("file:///tmp/m1_export_and_io.py#L497")[#L497].
- Also check README.md#getting-started, standalone #L3816, range #L10-20., #link("https://example.com#install")[#install], #v1.5.2, #PR-82, #todo, #define MAX 10, and #include <vector>.
- Valid Typst still works: #let custom_var = "hello"; #custom_var #sym.arrow.r #link("https://example.com")[#strong[Go]]."#;

        assert_eq!(
            validate_typst_document(anchors_and_prose),
            Vec::new(),
            "expected file#L anchors, link-body anchors, and prose # directives to pass strict validation"
        );

        let seg = PreparedTypstSegment::new(
            anchors_and_prose,
            0..anchors_and_prose.len(),
            &HashMap::default(),
            catalog.clone(),
        );
        let layout = seg.layout_for_style(&style);
        let rendered = layout.rendered_text();
        for expected in [
            "m1_hravatar_clean.py#L2839-L2876",
            "m1_kernels.py#L1281",
            "#L497",
            "README.md#getting-started",
            "#L3816",
            "#L10-20.",
            "#install",
            "#v1.5.2",
            "#PR-82",
            "#todo",
            "#define",
            "MAX 10",
            "#include <vector>",
            "hello",
            "→",
            "Go",
        ] {
            assert!(
                rendered.contains(expected),
                "expected rendered output to contain {expected:?}, got:\n{rendered}"
            );
        }
        assert!(
            !rendered.contains("#link(") && !rendered.contains("#strong["),
            "expected rich Typst links without plain-text fallback, got:\n{rendered}"
        );
        assert_eq!(layout.links().len(), 5);

        let subagent_excerpt = r#"= Post-Fail Ruling

- `man5050`: `-180deg = 27.447 dB` $[+12.69 "dB" "vs" v3]$ and $L1 + L2 <= p90$.

=== Root Cause B — $plus.minus 90 degree$ Ear Pinna Starvation

- *Symmetric `1:1` Visual & Array Evidence:* Comparing #link("file:///tmp/s3.png")[s3.png] vs #link("file:///tmp/vk.png")[vk.png] with #link("file:///tmp/m1_mesh_kinematics.py#L372-L417")[m1_mesh_kinematics.py#L372-L417] and #link("file:///tmp/m1_export_and_io.py#L497")[m1_export_and_io.py#L497] (`cov_p50 = 0.31x` $= 69%$ open void).

== 3. Binding Next Step

1. *Visual-Hull `l_alpha`:*
   - Because `pred_alpha == 1.0`, $\partial L_"alpha" / \partial h_v = 0$ identically on the forehead, and pure LaTeX $\frac{\partial f}{\partial x} + \hbar + \aleph_0$ compiles cleanly too.
   - *Subtract-before-add:* Remove `1.5 * compute_stage3_metric_depth_loss` (#link("file:///tmp/m1_hravatar_clean.py#L4308-L4314")[m1_hravatar_clean.py#L4308-L4314]).
   - In `_shared_base_pbr_impl` (#link("file:///tmp/m1_kernels.py#L1281-L1284")[m1_kernels.py#L1281-L1284]), $\pi (0.55 s)^2 approx 0.95 s^2$ guarantees watertight tessellation."#;

        let (norm_subagent, _) = preprocess_typst_segment(subagent_excerpt, 0, &HashMap::default());
        let world = ZedTypstWorld::new(&style.build_preamble(), &norm_subagent, catalog.clone())
            .expect("world creation");
        let compiled = typst::compile::<typst_layout::PagedDocument>(&world);
        assert!(
            compiled.output.is_ok(),
            "expected full subagent excerpt to compile cleanly without salvage fallback, got {:?}\nnormalized:\n{norm_subagent}",
            compiled.output.err().map(|errs| errs
                .into_iter()
                .map(|diag| diag.message.to_string())
                .collect::<Vec<_>>())
        );

        let subagent_seg = PreparedTypstSegment::new(
            subagent_excerpt,
            0..subagent_excerpt.len(),
            &HashMap::default(),
            catalog,
        );
        let subagent_layout = subagent_seg.layout_for_style(&style);
        let subagent_rendered = subagent_layout.rendered_text();
        let subagent_unwrapped = subagent_rendered.replace('\n', "");
        for forbidden in [
            "#link(",
            "\\partial",
            "\\pi",
            "diff",
            "planck",
            "alef",
            "*Subtract",
            "*Symmetric",
        ] {
            assert!(
                !subagent_rendered.contains(forbidden),
                "expected no fallback or raw LaTeX/removed-symbol artifact {forbidden:?}, got:\n{subagent_rendered}"
            );
        }
        for expected in [
            "v3",
            "±90°",
            "m1_mesh_kinematics.py#L372-L417",
            "m1_hravatar_clean.py#L4308-L4314",
            "m1_kernels.py#L1281-L1284",
            "𝜕",
            "ℏ",
            "ℵ",
            "𝜋",
            "≈",
        ] {
            assert!(
                subagent_unwrapped.contains(expected),
                "expected rendered subagent excerpt to contain {expected:?}, got:\n{subagent_rendered}"
            );
        }
        let unique_urls: collections::HashSet<&str> = subagent_layout
            .links()
            .iter()
            .map(|region| region.destination_url.as_ref())
            .collect();
        assert_eq!(unique_urls.len(), 6, "got links: {unique_urls:?}");

        let bad_alnum_math = "Delta $[+12.69 \"dB\" \"vs\" v3]$.";
        let alnum_diags = validate_typst_document(bad_alnum_math);
        assert!(
            alnum_diags
                .iter()
                .any(|diag| diag.message.contains("unknown variable: v3")),
            "expected strict validator to still report unquoted math identifier `v3`, got {alnum_diags:?}"
        );

        let bad_call = "Broken #nonexistent_typst_fn() call.";
        let call_diags = validate_typst_document(bad_call);
        assert!(
            call_diags.iter().any(|diag| diag
                .message
                .contains("unknown variable: nonexistent_typst_fn")),
            "expected strict validator to still report nonexistent Typst calls, got {call_diags:?}"
        );
    }

    #[gpui::test]
    fn typst_list_layout_compiles_once_and_caches_repeats(cx: &mut TestAppContext) {
        use gpui::{IntoElement, ListAlignment, ListState, Styled, list};

        let base_para = "= Layout Caching Overview\n\n\
Short check: *bold* and `inline_code` with #link(\"https://example.com/docs\")[docs] \
and math $f(x) = x^2 + 1$ with $x >= 0$.\n\n\
#table(columns: 3,\n\
[*Metric*], [*Before*], [*After*],\n\
[`CompileCount`], [`2`], [`1`],\n\
[`RepeatCompiles`], [`0`], [`0`],\n\
)\n\n";
        let source = base_para.repeat(4);
        let segment = cx.update(|cx| {
            let catalog = TypstFontCatalog::global_or_init(cx);
            Arc::new(PreparedTypstSegment::new(
                &source,
                0..source.len(),
                &HashMap::default(),
                catalog,
            ))
        });

        struct ThreadLikeListView {
            list_state: ListState,
            segment: Arc<PreparedTypstSegment>,
        }

        impl Render for ThreadLikeListView {
            fn render(
                &mut self,
                _window: &mut Window,
                cx: &mut gpui::Context<Self>,
            ) -> impl gpui::IntoElement {
                let seg = self.segment.clone();
                div().size_full().child(
                    list(
                        self.list_state.clone(),
                        cx.processor(move |_this, _ix: usize, _window, _cx| {
                            div()
                                .flex()
                                .w_full()
                                .justify_center()
                                .child(div().max_w(px(720.0)).w_full().child(
                                    div().flex().flex_col().w_full().child(div().w_full().child(
                                        TypstFrameElement::new(
                                            seg.clone(),
                                            TypstRenderStyle::default(),
                                        ),
                                    )),
                                ))
                                .into_any_element()
                        }),
                    )
                    .size_full(),
                )
            }
        }

        segment.reset_compile_count();
        let (view, cx) = cx.add_window_view(|_window, _cx| ThreadLikeListView {
            list_state: ListState::new(3, ListAlignment::Bottom, px(200.0)),
            segment: segment.clone(),
        });
        cx.simulate_resize(size(px(900.0), px(800.0)));
        cx.run_until_parked();
        assert_eq!(
            segment.compile_count(),
            1,
            "initial list layout should compile only once at the resolved width, skipping synthetic min-content probes"
        );
        assert_eq!(segment.cached_page_widths(), vec![Some(720.0)]);

        segment.reset_compile_count();
        for _ in 0..5 {
            view.update(cx, |_, cx| cx.notify());
            cx.run_until_parked();
        }
        assert_eq!(
            segment.compile_count(),
            0,
            "repeat frames at unchanged width should reuse cached Typst layouts"
        );

        let broken_stream = format!(
            "{source}\n#table(columns: 3,\n[*Col1*], [#nonexistent_typst_fn()], [*Col3*]\n)"
        );
        let broken_segment = cx.update(|_window, cx| {
            let catalog = TypstFontCatalog::global_or_init(cx);
            Arc::new(PreparedTypstSegment::new(
                &broken_stream,
                0..broken_stream.len(),
                &HashMap::default(),
                catalog,
            ))
        });
        let salvaged = broken_segment.layout_for_style(&TypstRenderStyle {
            page_width_pt: Some(720.0),
            ..TypstRenderStyle::default()
        });
        assert!(
            salvaged.rendered_text().contains("Layout Caching Overview")
                && !salvaged
                    .rendered_text()
                    .contains("= Layout Caching Overview"),
            "valid prefix blocks should salvage as rich Typst when trailing block has a syntax/eval error, got {:?}",
            salvaged.rendered_text()
        );
        assert!(
            salvaged.rendered_text().contains("#nonexistent_typst_fn()"),
            "invalid trailing block should fall back to escaped plain text, got {:?}",
            salvaged.rendered_text()
        );
    }

    #[test]
    fn validate_typst_document_with_links_extracts_clickable_links_and_ignores_code() {
        let source = concat!(
            "= Renders\n\n",
            "See #link(\"file:///tmp/real_a.png\")[A] and [B](file:///tmp/real_b.png#L10).\n",
            "Plain inline code path: `file:///tmp/plain_code.png`.\n",
            "Unwrapped backticked link: `#link(\"file:///tmp/backticked_link.png\")[C]`.\n",
            "External link: #link(\"https://example.com\")[Example].\n\n",
            "```typst\n",
            "#link(\"file:///tmp/in_fence.png\")[Ignored]\n",
            "```\n",
        );
        let report = validate_typst_document_with_links(source);
        assert!(
            report.diagnostics.is_empty(),
            "unexpected diagnostics: {:?}",
            report.diagnostics
        );
        let urls: Vec<&str> = report.links.iter().map(|link| link.url.as_str()).collect();
        assert_eq!(
            urls,
            vec![
                "file:///tmp/real_a.png",
                "file:///tmp/real_b.png#L10",
                "file:///tmp/backticked_link.png",
                "https://example.com",
            ]
        );
        assert_eq!(report.links[0].line, 3);
        assert!(report.links[0].snippet.contains("real_a.png"));
    }
}
