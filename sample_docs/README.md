# Sample Documents & Evaluation Test Set

This folder contains 3 small, non-personal sample files on a public topic (**Space & Astronomy**) for testing and demoing the Document RAG Chatbot (`MAX_FILES = 3`):

1. `solar_system_facts.pdf` — 2 pages of facts about Mars and Jupiter.
2. `voyager_mission.pptx` — 2 slides (plus speaker notes) about the Voyager 1 and 2 probes.
3. `exoplanets_notes.docx` — Word document with headings and paragraphs on exoplanet detection and the habitable zone.

---

## 5 Evaluation Questions

Upload all 3 files in the Streamlit sidebar, click **Index files**, and test these 5 questions:

1. **In Docs — PDF (`Page 1`):**
   > How long is a day on Mars, and why does Mars look red?
   - **Expected:** `"From your documents"`, cites `solar_system_facts.pdf — Page 1`, and highlights the supporting sentences in yellow.

2. **In Docs — PowerPoint (`Slide 1` & `Slide 2`):**
   > What did the Voyager probes carry, and when did Voyager 1 enter interstellar space?
   - **Expected:** `"From your documents"`, cites `voyager_mission.pptx — Slide 1` and `Slide 2`.

3. **In Docs — Word (`Section 'Detection Methods'` & `Section 'Habitable Zone'`):**
   > How does the transit method find exoplanets, and what is the Goldilocks zone?
   - **Expected:** `"From your documents"`, cites `exoplanets_notes.docx` with exact section/paragraph labels.

4. **Shared-Keyword Trap (NOT in Docs — Layer 2 Test):**
   > What camera resolution did the James Webb Space Telescope use to photograph Mars?
   - **Expected:** Shares keywords (*Mars*, *space*) so similarity may pass Layer 1, but the documents do not answer it—so the bot must switch to `"Not found in your documents. This answer comes from Gemini."` with **no** document citations.

5. **Completely Unrelated (NOT in Docs — Layer 1 Test):**
   > How do you make a sourdough bread starter from scratch?
   - **Expected:** Rejected quickly by the similarity threshold and answered with `"Not found in your documents. This answer comes from Gemini."`.
