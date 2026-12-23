# Volumes tab: UX prototypes

The Volumes tab has a
**Layout** strip above its toolbar that switches between the panel as it is today and three
redesigns. They drive the same tools, settings and data, so switching loses nothing, and the
choice is remembered. "Current" is the default.

## What was wrong

- Section titles, control labels and paragraphs of help were all 13 pt; group captions were 9 pt.
- Labels were a dim grey and help text dimmer still, on nearly the same grey as everything else.
- One column held four kinds of thing (segments, tools, analysis, export) with rules between them.
- The main button of a step looked like every other button.
- A segment's status was a dot told apart by colour alone.
- At 1440 points wide the toolbar ran off the window: "Smooth" could not be reached.

## Rules the redesigns follow

| Rule | From |
|---|---|
| Three text sizes: titles 15, controls 13, help 11 | [NN/g, visual hierarchy](https://www.nngroup.com/articles/visual-hierarchy-ux-definition/) |
| At most two levels of disclosure; the first shows what matters most | [NN/g, progressive disclosure](https://www.nngroup.com/articles/progressive-disclosure/) |
| Colour is never the only cue (status has shapes, tools have icons and names) | [WCAG 1.4.1](https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html) |
| Things to click are at least 24 points | [WCAG 2.5.8](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html) |
| Text contrast at least 4.5:1, both themes (a unit test checks the palette) | WCAG 1.4.3 |
| Tools keep their place; icons alone only where a name is one hover away | 3D Slicer's redesign: [vertical toolbar](https://discourse.slicer.org/t/new-segment-editor-layout-vertical-effect-toolbar/19649), [categories](https://discourse.slicer.org/t/organization-of-segment-editor-effects-into-categories/19208), [improvements](https://discourse.slicer.org/t/segment-editor-user-interface-improvements/9029) |

Each colour has one job: **orange** is active or the main button, **blue / teal / violet / pink**
are the four kinds of tool, **green** is done, **amber** is a warning, and a segment's own colour
is that segment.

## The three

- **A · Sections.** The same single panel, as cards, tools in a two-column grid that folds away
  while one is in use. Least to relearn; still a long scroll to analysis and export.
- **B · Stages.** Segments always in view, then tabs: Segment, Align, Analyze, Mesh & files. Tools by
  kind, with a search; they shrink to icons while one is in use.
- **C · Workbench.** Every tool in a rail on the left, its settings beside it, segments and
  results on the right. Nothing hides anything else, but it takes the most width.

MPR (**2D | MPR | ⟲** in the toolbar, the bar under each slice view, `M` and `R`) works the same in
every layout. So does the vessel view (*Vessel* in the toolbar, `V`): a pane across the bottom of the
view area, closed until it is opened. Its top edge is dragged to make it higher, a double-click
fills the area with it and back, and its controls wrap where it is narrow. It is dark in both
themes, as the images are.

## Known limits

- The Two scans section (`scans.rs`, `lines.rs`) only got its new header: it is being worked on in
  parallel, so its help text is still at the old size (that of registering by images and by
  matched points too), Match points is a fold inside the section's, Register is not a main button yet, Move
  looks like a label while off, its Undo and Redo (of the placement) are named like those of the
  segments, and its text says the centerline is "below" where it is in the Analyze tab.
- The 3D view's own controls are cut off when that view is narrow, in every layout, as before.
- In the light theme, the 3D view's labels are dark on dark, in every layout, as before.

## Also changed in the current layout

- Esc while renaming a segment keeps the old name and the tool in use (it saved the half-typed
  name and put the tool away).
- The status bar says what a click does while the centerline's ends are being placed.

## Code

`crates/polymix-segmentation/src/look/`: `mod.rs` (sizes, colours, shared widgets), `icons.rs`,
`panels.rs` (the layouts). Test scripts: `seg.look:stages`, `seg.stage:analyze`. Once one is
chosen, the others and the strip (`look_strip`) can go.
