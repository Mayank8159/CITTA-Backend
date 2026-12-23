# CITTA Large V3 frontend

Open [local chat](http://127.0.0.1:3000/chat), select **CITTA Large V3**, and choose **Hybrid Assistant**. The preview can use the local encyclopedia and calculator. A retrieval result is labelled as retrieval. Neural Chat and Text Completion require the corresponding mode to be available from the authenticated readiness endpoint. No neural V3 quality or availability is asserted by the preview.

## Local operation

On 22 December 2026 the frontend working tree switched to `main` at `fda99d2`. The V3 source remains in commit `03104ba` on `feature/medium-v15-chat`. Its tip `b1a5527` also includes mobile prompt visibility improvements and tests. Leave those changes intact. The already compiled local preview at `http://127.0.0.1:3000/chat` includes V3. The newer main checkout does not. Rebuilding main would replace that preview with the older UI. For a fresh V3 build, use a separate checkout of the feature tip with local server settings or first integrate the reviewed feature changes. No branch was switched as part of preview recovery.

The backend's private `runs/v3/frontend.patch` contains V3-only additions and integration hunks, checked in reverse against an isolated index at `b1a5527`. It excludes credentials and depends on the feature branch's V2 selector foundation. Do not apply it to the feature tip, which already contains these edits.

Start the local Python service on 127.0.0.1 port 8013 with the existing local server secret. In the sibling CITTA repository the ignored `.env.local` holds `CITTA_V3_URL` and `CITTA_V3_TOKEN`. The URL points to the loopback API. Never put the secret in browser settings or public variables. After a build, run the following command from the frontend directory.

```powershell
npm.cmd run start -- --hostname 127.0.0.1 --port 3000
```

After editing source, run `npm.cmd run build` before restarting. No public deployment or cloud configuration change is included. An external deployment would need its own approved HTTPS backend reachable from its Next.js server.

The server route enforces same-origin JSON, limits the request body to 16 KiB, allows only named operations and signs a random browser identifier in an HTTP-only strict cookie. It sends its own client ID and bearer header upstream. The ID remains browser-session scoped. Saved sessions may become inaccessible after cookie removal. Delete conversations before closing a shared browser. The proxy does not automatically retry writes. Streaming and stopping are unavailable in this preview.

## Research

Open [local research](http://127.0.0.1:3000/research). The V3 training section includes the four verified historical V2 measurements. Select sanitized `latest-metrics.json` files exported by the Colab trainer to inspect recent stage measurements. The importer accepts at most 30 files at once, 8 KiB each, keeps the latest 60 rows in page memory, and rejects unknown fields. Imported figures are labelled as local and do not affect service status. Schema validation does not prove provenance. Use trusted files and compare only matching validation splits.

## Verification on 2026-12-22

- Frontend unit suite passed 9 tests, including cookie tampering, browser isolation, origin checks, error sanitization and import validation.
- TypeScript, ESLint and Next.js 16.5.3 production build passed. An initial effect lint failure was corrected before the final checks.
- Playwright passed two isolated browser tests at 360 and 1280 pixels, covering preview status, restricted modes, citation presentation, model switching, the Research dashboard and horizontal layout.
- The Next.js route and local FastAPI service passed history, regeneration, feedback, cross-client denial, deletion and response token redaction. A separate Chromium test at 360 pixels used the running local Next.js server and actual local knowledge index. Both “what is imperamance” and “who was buddha” returned retrieval results. Test chats were deleted.
- Generation quality, actual Colab metric imports and public deployment remain unverified. Feedback controls record a rating without launching training.

## Frontend changes

New files in the adjacent CITTA project include `src/app/api/v3/route.ts`, `src/components/chat/large-v3.tsx`, `src/components/cognition/v3-report.tsx`, `src/lib/v3.ts`, `src/lib/v3-metrics.ts`, `tests/v3.spec.ts` and `tests/v3.test.ts`. Existing selector, shell connection checks, Research page and styling were updated in `src/components/chat/workspace.tsx`, `src/components/layout/shell.tsx`, `src/app/research/page.tsx` and `src/app/globals.css`. Local configuration was appended only to the ignored environment file.
