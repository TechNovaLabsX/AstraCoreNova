# AstraCoreNova Native Android design specification

The companion PNG is an original generated design concept, not a screenshot of a finished app. Follow the written constraints where it differs. Use original blue-star/orbit AstraCoreNova identity and familiar clean chat interactions; no third-party branding. Reuse launcher resources in android-branding/.

## Design system
White #FFFFFF surfaces; #F5F7FA history/draft panel; #17202B primary text; #65717F secondary text; #247BCA primary; #4CCEFF highlight; #DCE4EC divider; #B3261E error. Native Android typography (Roboto/system, Tamil supported fallback); 16sp chat text, 20sp title, 13sp metadata; margin 16dp; composer radius 24dp; 48dp minimum touch target. Use dynamic font scaling and contrast. One coherent light theme; dark mode only if requested later. Use Material icons or original paths, not ChatGPT branding.

## Screens and interactions
- Launch: original mark centered on pale background; fade to chat, no fake progress.
- Chat: top bar drawer toggle, app name, local model badge; messages scroll without scroll jumps; bottom multiline composer with attach, mic if genuine local dictation is implemented, send or stop; clear empty, generating, canceled and error states; selectable/copyable text. Attachments should not imply file understanding unless real parser handles it.
- History: swipe drawer, New chat, Search, Pinned and recent chats, rename/delete confirmation, settings; preserve chat IDs locally; no forced login or external sync.
- Model picker: Astra Mini Original/INT8 and new own checkpoint only after validation; clearly separate guided mode from experimental text; display measured memory/size and offline badge only when verified; model loading with cancelable progress.
- Settings: Model & response, Storage/history, Privacy, Appearance/accessibility, About; native navigation, export/delete data only on confirmation. Explicit permissions; no fake external APIs.
- Local data/import: picker with native document permissions, validate MIME and size, do not upload; report supported formats accurately.

## Motion and states
Launch crossfade 250ms; drawer slide 220ms ease-out; sheets 200ms; button press 90ms scale .97 and return 130ms; incoming response reveals tokens as actually generated (do not fabricate typing); stop cancels generation; cursor 500ms blink only when active; loading progress uses actual checkpoint stage; preserve focus and scroll; Reduce Motion uses instant or short fade. Use Compose animate*AsState and AnimatedVisibility, respect device animator scale. Never block UI thread during inference.

## Acceptance
Test 360/390/430dp widths, orientation changes, keyboards, TalkBack, font scaling, safe areas, history persistence, offline local inference, cancellation, unsupported files, app cold launch, no third-party AI network requests, and native APK install. PNG board is a reference, not a raster UI to embed in app.