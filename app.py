import json
import hashlib
import re
from datetime import datetime
from pathlib import Path

import streamlit as st
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


PROJECT_DIR = Path(__file__).parent
KNOWLEDGE_FILE = PROJECT_DIR / "knowledge_base" / "hl7_pid_to_fhir.md"
CHROMA_DIR = PROJECT_DIR / "chroma_db"
ENV_FILE = PROJECT_DIR / ".env"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MIN_RELEVANCE_SCORE = 0.35
SUPPORTED_MAPPINGS = (
    ("PID-3", "Patient.identifier"),
    ("PID-5", "Patient.name"),
    ("PID-7", "Patient.birthDate"),
    ("PID-8", "Patient.gender"),
)

def build_vector_store() -> Chroma:
    """Load the mapping document, chunk it, embed it, and persist it in Chroma."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    document_text = KNOWLEDGE_FILE.read_text(encoding="utf-8")
    collection_suffix = hashlib.sha256(document_text.encode("utf-8")).hexdigest()[:12]
    sections = [
        section.strip()
        for section in re.split(r"(?m)(?=^## PID-)", document_text)
        if section.strip().startswith("## PID-")
    ]
    chunks = [
        Document(
            page_content=section,
            metadata={"source": str(KNOWLEDGE_FILE.relative_to(PROJECT_DIR))},
        )
        for section in sections
    ]

    vector_store = Chroma(
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name=f"hl7_pid_mappings_{collection_suffix}_v2",
    )
    if vector_store._collection.count() == 0:
        vector_store.add_documents(chunks)
    return vector_store


@st.cache_resource
def get_vector_store() -> Chroma:
    return build_vector_store()


def retrieve_mappings(pid_segment: str) -> list[tuple[Document, float]]:
    fields = parse_pid_segment(pid_segment)
    if fields is None:
        return []
    if not any(fields.get(field) for field, _ in SUPPORTED_MAPPINGS):
        return []

    vector_store = get_vector_store()
    query = "HL7 v2 PID to FHIR R4 Patient mapping: " + " ".join(
        f"{hl7_field} {fhir_field}" for hl7_field, fhir_field in SUPPORTED_MAPPINGS
        if fields.get(hl7_field)
    )
    return [
        (document, score)
        for document, score in vector_store.similarity_search_with_relevance_scores(
            query, k=len(SUPPORTED_MAPPINGS)
        )
        if score >= 0
    ]


def deduplicate_mappings(
    retrieved: list[tuple[Document, float]],
) -> list[tuple[Document, float]]:
    unique_results: dict[tuple[str, str], tuple[Document, float]] = {}
    for document, score in retrieved:
        key = (document.page_content, document.metadata.get("source", ""))
        if key not in unique_results:
            unique_results[key] = (document, score)
    return list(unique_results.values())


def parse_pid_segment(pid_segment: str) -> dict[str, str] | None:
    fields = pid_segment.strip().split("|")
    if not fields or fields[0].strip().upper() != "PID":
        return None
    return {
        f"PID-{field_number}": fields[field_number].strip()
        for field_number in range(1, len(fields))
        if fields[field_number].strip()
    }


def normalized_pid_values(pid_segment: str) -> dict[str, object]:
    fields = parse_pid_segment(pid_segment) or {}
    identifier_values = [item for item in fields.get("PID-3", "").split("~") if item]
    name_values = [item for item in fields.get("PID-5", "").split("~") if item]
    names = []
    for name_value in name_values:
        name_parts = name_value.split("^")
        name = {"family": name_parts[0]} if name_parts and name_parts[0] else {}
        given = [part for part in name_parts[1:3] if part]
        if given:
            name["given"] = given
        if len(name_parts) > 3 and name_parts[3]:
            name["suffix"] = [name_parts[3]]
        if name:
            names.append(name)
    gender_values = {"M": "male", "F": "female", "O": "other", "U": "unknown"}
    raw_date = fields.get("PID-7", "")
    birth_date = ""
    if re.fullmatch(r"\d{8}", raw_date):
        try:
            birth_date = datetime.strptime(raw_date, "%Y%m%d").date().isoformat()
        except ValueError:
            pass
    return {
        "PID-3": [identifier.split("^")[0] for identifier in identifier_values],
        "PID-5": names,
        "PID-7": birth_date,
        "PID-8": gender_values.get(fields.get("PID-8", "").upper(), ""),
    }


def retrieved_mapping_fields(retrieved: list[tuple[Document, float]]) -> set[str]:
    return {
        match.group(1)
        for document, _ in retrieved
        if (match := re.search(r"^## (PID-\d+) to Patient\.\S+", document.page_content, re.MULTILINE))
    }


def complete_patient_json(
    patient_json: dict[str, object],
    pid_segment: str,
    retrieved: list[tuple[Document, float]],
) -> dict[str, object]:
    values = normalized_pid_values(pid_segment)
    mapping_fields = retrieved_mapping_fields(retrieved)
    completed = {"resourceType": "Patient"}

    if "PID-3" in mapping_fields and values["PID-3"]:
        completed["identifier"] = [{"value": value} for value in values["PID-3"]]
    if "PID-5" in mapping_fields and values["PID-5"]:
        completed["name"] = values["PID-5"]
    if "PID-7" in mapping_fields and values["PID-7"]:
        completed["birthDate"] = values["PID-7"]
    if "PID-8" in mapping_fields and values["PID-8"]:
        completed["gender"] = values["PID-8"]
    return completed


def generate_patient(pid_segment: str, retrieved: list[tuple[Document, float]]) -> str:
    return json.dumps(complete_patient_json({}, pid_segment, retrieved), indent=2)


def mapped_fields(patient_json: str) -> list[tuple[str, str]]:
    patient = json.loads(patient_json)
    return [
        (hl7_field, fhir_field)
        for hl7_field, fhir_field in SUPPORTED_MAPPINGS
        if (
            (fhir_field == "Patient.identifier" and patient.get("identifier"))
            or (fhir_field == "Patient.name" and patient.get("name"))
            or (fhir_field == "Patient.birthDate" and patient.get("birthDate"))
            or (fhir_field == "Patient.gender" and patient.get("gender"))
        )
    ]


def validate_pid_segment(pid_segment: str) -> list[str]:
    fields = parse_pid_segment(pid_segment)
    if fields is None:
        return ["This application currently supports HL7 v2 PID segments only."]
    if len(pid_segment.strip().split("|")) < 2:
        return ["The PID segment is malformed. Include the pipe-separated PID fields."]
    errors = []
    raw_date = fields.get("PID-7", "")
    if raw_date and (not re.fullmatch(r"\d{8}", raw_date) or not _valid_date(raw_date)):
        errors.append("PID-7 is malformed. Use an eight-digit YYYYMMDD date.")
    raw_gender = fields.get("PID-8", "")
    if raw_gender and raw_gender.upper() not in {"M", "F", "O", "U"}:
        errors.append(f"PID-8 value '{raw_gender}' is unsupported; gender was omitted.")
    return errors


def _valid_date(raw_date: str) -> bool:
    try:
        datetime.strptime(raw_date, "%Y%m%d")
        return True
    except ValueError:
        return False


def conversion_explanations(pid_segment: str, retrieved: list[tuple[Document, float]]) -> list[str]:
    fields = parse_pid_segment(pid_segment) or {}
    values = normalized_pid_values(pid_segment)
    mapping_fields = retrieved_mapping_fields(retrieved)
    explanations = []
    if "PID-3" in mapping_fields and values["PID-3"]:
        explanations.append(f"PID-3\n{fields['PID-3']}\n→ identifier value(s) = {', '.join(values['PID-3'])}\n→ maps to Patient.identifier")
    if "PID-5" in mapping_fields and values["PID-5"]:
        names = "\n".join(
            f"family = {name.get('family', '')}; given = {name.get('given', [])}; suffix = {name.get('suffix', [])}"
            for name in values["PID-5"]
        )
        explanations.append(f"PID-5\n{fields['PID-5']}\n→ {names}\n→ maps to Patient.name")
    if "PID-7" in mapping_fields and values["PID-7"]:
        explanations.append(f"PID-7\n{fields['PID-7']}\n→ converted from YYYYMMDD\n→ {values['PID-7']}\n→ maps to Patient.birthDate")
    if "PID-8" in mapping_fields and values["PID-8"]:
        explanations.append(f"PID-8\n{fields['PID-8']}\n→ {values['PID-8']}\n→ maps to Patient.gender")
    return explanations


def main() -> None:
    st.set_page_config(
        page_title="HL7 PID to FHIR Patient — RAG Converter",
        page_icon="",
        layout="centered",
    )
    st.markdown(
        """
        <style>
        :root { --navy: #12304a; --teal: #087f8c; --aqua: #dff4f4; --ink: #263b4a; --muted: #5e7280; --canvas: #f3f8fb; --line: #cfe1ea; --white: #ffffff; }
        .stApp { background: var(--canvas); color: var(--ink); }
        .block-container { max-width: 960px; padding: 2.5rem 1.5rem 3rem; }
        .hero { background: var(--white); border: 1px solid #bddbe5; border-top: 5px solid var(--teal); border-radius: 16px; padding: 1.7rem 2rem; margin-bottom: 1rem; box-shadow: 0 8px 24px rgba(18, 48, 74, .08); }
        .hero h1 { color: var(--navy); margin: 0 0 .35rem; font-size: 2rem; letter-spacing: 0; }
        .hero p { color: var(--muted); margin: 0; font-size: 1rem; line-height: 1.45; }
        .section { background: var(--white); border: 1px solid var(--line); border-radius: 12px; padding: 1.15rem 1.35rem; margin: .85rem 0; box-shadow: 0 4px 14px rgba(18, 48, 74, .05); }
        .section h2 { color: var(--teal); font-size: 1.12rem; letter-spacing: 0; margin: 0 0 .45rem; }
        .helper { color: var(--muted); font-size: .9rem; margin: 0 0 .8rem; }
        .flow { display: flex; align-items: stretch; gap: .35rem; color: var(--navy); }
        .flow-step { background: #e9f6f7; border: 1px solid #b9dfe2; border-radius: 9px; padding: .65rem .55rem; text-align: center; flex: 1; }
        .flow-step:nth-of-type(even) { background: #e8f0f8; border-color: #c8dbea; }
        .flow-step strong { display: block; font-size: .84rem; }
        .flow-step small { display: block; color: var(--muted); font-size: .7rem; line-height: 1.25; margin-top: .25rem; }
        .arrow { align-self: center; color: var(--teal); font-size: 1rem; }
        .mapping { color: var(--teal); padding: .45rem .7rem; border-left: 3px solid #79c8cb; background: #f1fbfb; margin: .35rem 0; border-radius: 0 6px 6px 0; }
        textarea { border: 1px solid #a9cbd8 !important; border-radius: 10px !important; background: #fbfdfe !important; color: var(--ink) !important; padding: .85rem !important; }
        textarea:focus { border-color: var(--teal) !important; box-shadow: 0 0 0 2px rgba(8, 127, 140, .14) !important; }
        .stButton > button, .stButton > button[kind="primary"] { background: var(--teal) !important; color: var(--white) !important; border: 1px solid #066b76 !important; border-radius: 9px; font-weight: 600; min-height: 2.8rem; box-shadow: 0 4px 10px rgba(8, 127, 140, .18); }
        .stButton > button:hover, .stButton > button[kind="primary"]:hover { background: var(--navy) !important; border-color: var(--navy) !important; color: var(--white) !important; }
        [data-testid="stAlert"] { border-radius: 10px; border: 1px solid #b9d9e6; background: #eaf5fa; color: var(--navy); }
        [data-testid="stAlert"] [data-testid="stAlertContentWarning"] { color: #665126; }
        [data-testid="stCode"] { background: var(--navy); border: 1px solid #254c67; border-radius: 10px; padding: .35rem; box-shadow: 0 6px 16px rgba(18, 48, 74, .16); }
        [data-testid="stCode"] pre { color: #e4f5f5 !important; max-height: 220px; overflow-y: auto; margin: 0 !important; }
        [data-testid="stCaptionContainer"] { color: var(--teal); }
        @media (max-width: 650px) { .block-container { padding: 1.5rem .8rem 2rem; } .hero { padding: 1.35rem; } .hero h1 { font-size: 1.65rem; } .flow { flex-direction: column; } .flow-step, .arrow { width: 100%; } .arrow { text-align: center; transform: rotate(90deg); } }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <h1 style="color: #12304a; margin: 0 0 1rem;">HL7 PID to FHIR Patient — RAG Converter</h1>
        <div class="section"><div class="flow">
        <div class="flow-step"><strong>HL7 PID</strong></div><b class="arrow">&#8594;</b>
        <div class="flow-step"><strong>RAG Retrieval</strong></div><b class="arrow">&#8594;</b>
        <div class="flow-step"><strong>FHIR R4 Patient</strong></div>
        </div></div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section"><h2>1. HL7 PID Input</h2>', unsafe_allow_html=True)

    pid_segment = st.text_area(
        "PID segment",
        value="PID|1||A987654^^^HOSPITAL^MR||Williams^Sophia^Marie||19860322|F",
        height=120,
        label_visibility="collapsed",
    )

    st.markdown("Supported: PID-3, PID-5, PID-7, PID-8")
    map_clicked = st.button("Map to FHIR Patient", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if map_clicked:
        if not pid_segment.strip():
            st.warning("Enter a PID segment first.")
            return
        validation_errors = validate_pid_segment(pid_segment)
        if validation_errors:
            for error in validation_errors:
                st.warning(error)
            return
        parsed_fields = parse_pid_segment(pid_segment)

        with st.spinner("Retrieving mapping information and generating Patient JSON..."):
            retrieved = deduplicate_mappings(retrieve_mappings(pid_segment))

            if not retrieved:
                st.info("Mapping not found in the knowledge base")
                return

            patient_json = generate_patient(pid_segment, retrieved)

        patient = json.loads(patient_json)
        parsed_rows = [
            {
                "HL7 Field": field,
                "Input Value": parsed_fields.get(field, "Not provided"),
                "Meaning": meaning,
            }
            for field, meaning in (
                ("PID-3", "Patient ID"),
                ("PID-5", "Patient Name"),
                ("PID-7", "Date of Birth"),
                ("PID-8", "Gender"),
            )
        ]
        identifier_values = ", ".join(item.get("value", "") for item in patient.get("identifier", []))
        name_values = [
            " ".join(name.get("given", []) + ([name["family"]] if name.get("family") else []))
            for name in patient.get("name", [])
        ]
        retrieved_fields = retrieved_mapping_fields(retrieved)

        mapping_rows = [
            {
                "HL7 Field": field,
                "Raw HL7 Value": parsed_fields.get(field, "Not provided"),
                "HL7 Meaning": meaning,
                "FHIR Field": fhir_field,
                "Converted Value": converted,
            }
            for field, meaning, fhir_field, converted in (
                ("PID-3", "Patient Identifier", "Patient.identifier", identifier_values or "Not provided → Omitted"),
                ("PID-5", "Patient Name", "Patient.name", ", ".join(name_values) or "Not provided → Omitted"),
                ("PID-7", "Date of Birth", "Patient.birthDate", patient.get("birthDate", "Not provided → Omitted")),
                ("PID-8", "Administrative Sex", "Patient.gender", patient.get("gender", "Not provided → Omitted")),
            )
        ]
        st.markdown('<div class="section"><h2>2. HL7 → FHIR Field Mapping</h2>', unsafe_allow_html=True)
        st.table(mapping_rows)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section"><h2>3. RAG Retrieved Mapping Rules</h2>', unsafe_allow_html=True)
        st.caption("Unique mapping rules retrieved for this conversion.")
        rag_rows = []
        for document, score in retrieved:
            mapping_match = re.search(r"^## (PID-\d+) to Patient\.(\S+)", document.page_content, re.MULTILINE)
            if mapping_match:
                field, destination = mapping_match.groups()
                rag_rows.append({
                    "Retrieved Rule": f"{field} → Patient.{destination}",
                    "Used For": dict((row["HL7 Field"], row["Meaning"]) for row in parsed_rows).get(field, "PID mapping"),
                    "Source": Path(document.metadata["source"]).name,
                    "Score": f"{score:.2f}",
                })
        st.table(rag_rows)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section"><h2>4. Final FHIR R4 Patient JSON</h2>', unsafe_allow_html=True)
        st.code(patient_json, language="json")
        st.button("Copy JSON", key="copy_json", help="The code box above includes a copy control.")
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()