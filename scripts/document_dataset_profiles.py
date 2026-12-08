"""Write dataset-specific 30-field profiles from retained manifests and public annotations. No model selection."""

import json
import zipfile
from collections import Counter
from hashlib import sha256

from scripts.build_graduation_inventory import ROOT
from scripts.prepare_medical_benchmarks_v2 import bioc_documents
from scripts.render_graduation_appendices import BOOK, append, table

FIELDS = [
    "Definition",
    "Origin/publisher",
    "URL/DOI",
    "Version",
    "Licence",
    "Purpose",
    "Format",
    "Directory",
    "Schema",
    "Field meanings",
    "Actual samples",
    "Classes/types",
    "Distribution",
    "Permitted example",
    "Preprocessing",
    "Cleaning",
    "Normalization",
    "Augmentation",
    "Deduplication",
    "Leakage limits",
    "Split",
    "Checksum",
    "Versioning",
    "Download/restore",
    "Pipeline usage",
    "Readers/processors",
    "Models",
    "Metrics",
    "Limitations",
    "Privacy/licensing risks",
]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def main():
    state = read("AI_PROJECT_STATUS.json")
    kg = state["knowledge_graph"]
    ham = read("artifacts/skin_v2/dataset/split_evidence.json")
    frozen = read("artifacts/benchmarks/fresh/biored/frozen-manifest.json")
    corpus = read("artifacts/knowledge/v2/manifest.json")
    terms = read("artifacts/ontology/mesh2026/draft-registry.json")
    digits = read("artifacts/skin_v2/ood_digits/manifest.json")
    profiles = []

    def profile(name, values):
        if len(values) != 30:
            raise ValueError(f"Dataset profile {name} must have30 explicit fields")
        profiles.append({"name": name, **dict(zip(FIELDS, values, strict=True))})

    profile(
        "HAM10000 training/validation/test",
        [
            "Dermoscopy image classification data",
            "HAM10000 authors; local Kaggle ingestion configuration",
            "https://doi.org/10.1038/sdata.2018.161 ; configs/pipeline/data.yaml names kmader/skin-cancer-mnist-ham10000",
            "Local source metadata SHA-bound snapshot; original release version from source data",
            "Dataset reuse licence receipt must be verified separately; paper/code licence not substituted",
            "Research skin classification, calibration and reliability",
            "JPG + CSV + JSONaudit",
            "artifacts/data_ingestion/raw ; artifacts/skin_v2/dataset",
            "lesion_id,image_id,dx,dx_type,age,sex,localization,image_path,image_sha256",
            "See detailed HAM dictionary; lesion_id group, image_id image, dx diagnosis",
            10015,
            ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
            {k: v["class_distribution"] for k, v in ham["splits"].items()},
            "Public anonymized image identifiers/class names only; no redistributed image in handbook",
            "Resize/normalize224 per selected model; labels/checkpoint metadata binding",
            "Missing images/ambiguous duplicate bytes raise; age missing not silently diagnosis-imputed",
            "ImageNet normalization in actual predictor; preserve class order",
            "Train-only transforms configured; no new dermatology training in this turn",
            "Audit image_id and pixel/file hash overlaps plus lesion groups",
            "Group/image/hash overlap0; patient/site/pretraining disjointness not proven",
            {k: {"rows": v["rows"], "groups": v["groups"]} for k, v in ham["splits"].items()},
            ham["source_metadata_sha256"],
            "Immutable split CSV hashes in split_evidence.json",
            "Restore original permitted raw archive/config; prepare_skin_dataset refuses existing output",
            "Train→validation selection→validation calibration→independent test→gate→ABSTAINED",
            "prepare_skin_dataset.py; splits.py; dataset_audit.py; train/evaluate_skin_v2.py",
            "ViT; no old HAM checkpoint used to claim leakage fixed",
            "accuracy/macroF1/balancedrecall/AUC/ECE/Brier/NLL/latency/OOD",
            "Small imbalanced dermoscopy distribution; smartphone generalization unproven",
            "Verify original image reuse rights; research images are not proof of clinical deployment permission",
        ],
    )
    native = {}
    with zipfile.ZipFile(ROOT / "artifacts/benchmarks/fresh/biored/BIORED.zip") as archive:
        for split, member in (("train", "Train"), ("development", "Dev"), ("consumed_holdout", "Test")):
            documents = bioc_documents(json.loads(archive.read(f"BioRED/{member}.BioC.JSON")))
            native[split] = {
                "documents": len(documents),
                "mention_types": dict(Counter(m["native_type"] for d in documents for m in d["mentions"])),
                "relation_types": dict(Counter(r["infons"]["type"] for d in documents for r in d["relations"])),
            }
    profile(
        "BioRED human annotations",
        [
            "Biomedical abstract entity/relation annotations",
            "NCBI BioRED authors/release",
            frozen["source"],
            frozen["archive_sha256"],
            "Retained README PUBLIC DOMAIN NOTICE; cite original authors",
            "Native NER/linking/relation engineering evaluation",
            "ZIP containing BioC JSON/PubTator/README",
            "artifacts/benchmarks/fresh/biored",
            "documents/passages(offset,text)/annotations(id,infons,locations)/relations(infons.entity1/entity2/type/novel)",
            "Locations use exact character offsets; relation IDs are concepts, not local mention annotation IDs",
            600,
            sorted({k for v in native.values() for k in v["mention_types"]}),
            native,
            "Schema/annotation identifiers; held predictions already consumed, never reused for selection",
            "Assemble passage text at original offsets; map native DiseaseOrPhenotypicFeature family explicitly",
            "Fail on source annotation substring mismatch",
            "No lowercasing source before offset validation; masks only model features",
            "No synthetic medical examples generated",
            "PMID overlap exclusion and normalized text SHA overlap check for new held cohort",
            "Unknown upstream pretrained data overlap; document labels need not have a local sentence span",
            "Original400/100/100; newheld100 already consumed. NewRE encoder uses400train100dev only",
            frozen["archive_sha256"],
            "frozen-manifest.json + holdout-consumption.json; models/policy/source hashes pinned",
            "prepare_medical_benchmarks_v2; retained archive with primary rights notice",
            "NER specialist training + oracle MeSH linking + native Association one-v-rest; no5predicate relabelling",
            "prepare_medical_benchmarks_v2.py; train_biomedical_ner.py; train_relation_encoder.py; evaluate_medical_holdout_v2.py",
            "BiomedBERT token/sequence classifiers, GLiNER baseline, semantic linking ranker",
            "Exact familyspanF1/oracleaccuracy/candidaterecall/nativeAssociationP/R/F1",
            "English research abstracts; not independent clinical7-typeVI labels",
            "Public release permission retained; data correctness and hospital applicability remain separate",
        ],
    )
    profile(
        "NCBI Disease annotations and combined NER corpus",
        [
            "Published English disease entity annotations",
            "NCBI Disease authors; official-loader referenced pinned mirror",
            "https://github.com/spyysalo/ncbi-disease ; original-data pinned revision in preparation script",
            "5a266c6fc76fb2b5184cfa397ff0a5ecdb133aec",
            "Retained original-data LICENSE PUBLIC DOMAIN NOTICE",
            "Train/dev NER, historical old-test diagnostic distinct from new BioRED held",
            "PubTator TXT → exact-span JSON",
            "artifacts/evidence/knowledge_graph/ncbi_disease ; fresh/biored training.json/development.json",
            "PMID|t|title, PMID|a|abstract; tab-separated start,end,surface,type,concepts",
            "Text=title+' '+abstract; spans must match exact text; concept IDs may be composite/unsupported",
            {
                "combined_train": frozen["training_documents"],
                "combined_dev": frozen["development_documents"],
                "historical_ncbi_dev": 100,
                "historical_ncbi_test": 100,
            },
            "Disease native corpus; combined family mapping explicit",
            "Per-split counts and invalid-training exclusions retained in frozen manifest",
            "Use public identifiers/schema, not fabricated gold",
            "Parse source texts/spans, combine with BioRED for NER",
            "Invalid training offset documents excluded with reason, no gold edits",
            "Preserve exact source chars; standardized JSON serialization only",
            "None generated",
            "Exclude oldtestIDs/devIDs/newheldIDs from training",
            "Old NCBI test .5722/.3811 remains historical; not tuning data",
            "981train199dev combined;100oldNCBItest separate consumed cohort",
            frozen["ncbi_training_raw_sha256"],
            "Pinned mirror revision + source/rights hashes",
            "Download-only parser/import scripts; primary HTTP failure and mirror provenance retained",
            "DomainNER training + old error diagnostic (development only)",
            "evaluate_disease_linking.py; analyze_medical_development.py; prepare_medical_benchmarks_v2.py",
            "GLiNER baseline and BiomedBERT specialist",
            "English strict disease/familyspanF1,oraclelinking,docbootstrapCI",
            "Disease only, little direct evidence about7types/Vietnamese",
            "No local medical approval implied by public-domain benchmark",
        ],
    )
    profile(
        "MeSH2026 and Wikidata Vietnamese aliases",
        [
            "Terminology/ontology registry, not a supervised training dataset",
            "US NLM MeSH; Wikidata P486 mappings",
            "https://www.nlm.nih.gov/mesh/ ; https://www.wikidata.org/wiki/Wikidata:Licensing",
            terms["version"],
            "MeSH terms require attribution/version/no endorsement; Wikidata CC0; MTMS not imported",
            "Candidate concept generation/normalization/linking and hierarchy provenance",
            "Descriptor XML + JSON registry + normalized NPY vectors",
            "artifacts/ontology/mesh2026",
            "descriptorID,label,aliases,vi_aliases,entity_types,tree_numbers,definition,source_uri,alias_provenance",
            "Concept ID stable namespace; tree numbers hierarchy positions; source aliases are not clinically reviewed equivalence",
            len(terms["terms"]),
            "Coarse7projecttypes where mapped; not complete semantic-type gold",
            {
                "vi_aliases": sum(len(t.get("vi_aliases", [])) for t in terms["terms"].values()),
                "dense_supported_descriptors": 20709,
            },
            "Descriptor codes/labels and namespace examples; no invented medical triples",
            "Parse primary descriptors then source-authored alias mapping and source SHA",
            "No free translation or guessed clinical equivalences",
            "NFC/casefold matching while preserving original mention offsets",
            "No synthetic synonyms",
            "Exact alias sets/code IDs; ambiguous aliases retained for disambiguation",
            "Public terminology may overlap pretrained corpora; serving mappings remain disabled/unreviewed",
            "No supervised train/val/test for ontology; ranker labels use separate annotation corpora",
            terms["sha256"],
            "namespace/version/content SHA in graph snapshots",
            "import_medical_terminology and build_semantic_terminology, resumable shards",
            "lexical+dense candidate lookup→reranking→calibrated NIL→draft concepts",
            "terminology.py; semantic_linking.py; seeds.py; import/build scripts",
            "BGE-M3 vectors + small logistic candidate ranker + isotonic calibration",
            "CandidateRecall@64/linkingaccuracy/NILcoverage, not ontology classificationaccuracy",
            "Vietnamese/type mappings unreviewed; abbreviations and unsupported IDs",
            "Licence permission does not approve alias/type/medical knowledge; no UMLS/SNOMED licence claim",
        ],
    )
    profile(
        "Medical Knowledge Corpus",
        [
            "Source-backed bilingual document/chunk knowledge evidence",
            "Actual publisher list in source inventory; MedlinePlus/PMC/NCI/CDC/Ministry of Health",
            "Per-source sourceURL/licenceURL retained in manifest",
            sha256((ROOT / "artifacts/knowledge/v2/manifest.json").read_bytes()).hexdigest(),
            "Per-source rights verification; no universal licence for all documents",
            "Research ingestion/retrieval/graph construction; no unapproved servinggeneration",
            "raw.bin/text.md/metadata.json/policy evidence + PGchunks/vector/search projections",
            "artifacts/knowledge/v2 + isolated new tenant stores",
            "See corpus metadata fields and DATA_DICTIONARY",
            "Rights, publisher identity, clinical approval and model confidence are separate fields",
            {"documents": 42, "chunks": 447, "English_chunks": 419, "Vietnamese_chunks": 28},
            "Specialty/language/topic labels are metadata, not clinical targetclasses",
            dict(Counter(r["language"] for r in corpus["records"])),
            "Source identifiers/hashes and permitted summaries; avoid long third-party quotations",
            "Publisher parsing→OCRfallback→clean→dedup→semanticchunks→embed→index",
            "Preserve paragraphs; reject rights/purpose failures; retain blocked receipts",
            "NFC/text whitespace rules source-specific, raw hashes retained",
            "No fabricated source docs/relations",
            "Content hashes and near-duplicate candidates; version-aware lifecycle",
            "Topic/source-family splits for query benchmarks; clinical/pretraining independence not proven",
            "Not supervised train/test; benchmark query family assignments separate",
            "Raw/text/policy SHA for every actual record; metadata_snapshot_path",
            "Immutable content versions, governance revision and supersedes links",
            "collect_knowledge --research-only; ingest-only newtenant; rebuild graph and verify same manifest",
            "KB→dense/BM25→graphdraft→research evidence candidates→serving approval gate",
            "collect_knowledge.py; run_knowledge_experiment.py; build_medical_graph.py; synchronize_medical_knowledge.py",
            "BGE-M3/GLiNER/optionalBiomedNER/linker; generator not allowed on draft",
            "SourcefindingRecall/MRR/nDCG, syncintegritycounts; no clinicalansweraccuracy",
            "Small/uneven corpus;28VIchunks; missing clinical relation coverage",
            "All42draft; public does not imply outboundprovider permission; WHO/other blocked sources not pretended imported",
        ],
    )
    profile(
        "Retrieval benchmarks v2 and fresh v3",
        [
            "Bilingual source-finding weak qrels",
            "Project query authors, grounded in actual source topic identity",
            "configs/retrieval_benchmark_v2.json ; configs/retrieval_benchmark_fresh_v3.json",
            "Versioned query config SHA and consumption seal",
            "Project-authored query text; underlying corpus per-source licence",
            "Development selection and matched local retriever evaluation",
            "JSON families/cases + result/traces/CI",
            "configs ; artifacts/evidence/knowledge_graph/fresh_retrieval",
            "case_id,question,family,split,relevant_sources,mode,ranked_chunk_ids,metrics,trace",
            "Qrels relevant source identity incomplete; multiple sourcefinding not clinical multi-hop",
            {"v2_development": 56, "v2_old_holdout": 64, "v3_development": 24, "v3_consumed_holdout": 32},
            "Source topics/languages, not diagnosis labels",
            "v3sevenfamilies,fourholdoutfamilies; translations stay in same family",
            "Query text examples clearly sourcefinding, no patientcasegold",
            "MedicalQueryProcessor variations selected development only",
            "Freeze config before held access; keep prior outcomes",
            "NFC/whitespace/bounded aliases",
            "Paraphrases/translations are authored queries, not synthetic medicalfacts",
            "Group by topic/source version; assert freshsource families absent old config",
            "Both held benchmarks already consumed, only regression repeats allowed",
            "Development/holdout source families exclusive per config",
            "Queryconfig hashes/selected.json/execution fingerprints",
            "New meaningful unseen queries required for future independent efficacy claims",
            "Restore config/result files; do not delete consumption marker",
            "Dense/BM25/Hybrid/Hybrid+CE/Graph/Adaptive on matched corpus",
            "run_retrieval_development.py; benchmark_adaptive_graph_v2.py",
            "BGE-M3 and crossencoder; no LLMjudge/provider generation",
            "Recall@K/MRR/nDCG/latency/graphhits/sourceclusterCI",
            "Weak incomplete labels, only4newheldclusters; graphweight0selected",
            "No patientdata; cannot publish as clinician-adjudicated medical QA",
        ],
    )
    synth = {
        p.name: len(json.loads(p.read_text(encoding="utf-8")).get("cases", []))
        for p in (ROOT / "benchmarks").glob("*.json")
    }
    profile(
        "Synthetic agent/claim/document/patient/appointment fixtures",
        [
            "Explicit software protocol cases, not medical research gold",
            "Project test authors",
            "benchmarks/*.json ; tests ; patients/synthetic.py ; bookings/synthetic.py",
            "Version fields and source hashes",
            "Repository/source-specific terms; not a licence for real patient data",
            "Exercise contracts, authorization, safety and deterministic task logic",
            "JSON + Python fixture objects",
            "benchmarks ; tests ; synthetic adapters",
            "Case schemas vary by benchmark; field catalog and source JSON kept",
            "Expected actions/verdicts refer to fixture protocol, not real clinical truth",
            synth,
            "Expected intents/tools/verdict states per case",
            synth,
            "Existing fixture schemas; no new fabricated medical evaluation data generated here",
            "Load benchmark fixture, bind test-double ports",
            "Explicit scenario validation in tests",
            "According to fixture parser/schema",
            "No actual patientdataaugmentation",
            "Independent tenant/schema fixtures rather than corpus ingestion",
            "Not appropriate for estimating real clinical generalization",
            "No real-world train/test split claim",
            "File SHA in repository_inventory",
            "Git/source hash + benchmark_version",
            "Restore source fixtures from repository",
            "Unit/contract/regression and demo-only adapters",
            "run_ai03/ai04/ai05/ai08 benchmark scripts, tests/agents/claims/documents/patients/bookings",
            "Mostly deterministic application/tools; test doubles explicitly marked",
            "Protocol intent/tool/task/safety rates only",
            "Few designed scenarios; not representative of hospital requests",
            "Keep separate from public corpus; don't promote fixture approvals to realknowledge",
        ],
    )
    profile(
        "UCI digit OOD",
        [
            digits["scope"],
            digits["attribution"],
            digits["doi"],
            digits["retrieved_at"],
            digits["license"],
            "Limited non-dermatology input scope for confidence-based OOD evaluation",
            "Original TXT + derived PNG + JSON manifest",
            "artifacts/skin_v2/ood_digits",
            "split,row,source,label,path,pixels_sha256,file_sha256,source_sha256",
            "Digit label0-9; val/test role for OOD threshold and evaluation, not lesion labels",
            len(digits["records"]),
            10,
            dict(Counter(str(r["split"]) + ":" + str(r["label"]) for r in digits["records"])),
            "Digit identifiers/labels; no clinical image examples",
            "Derive image rendition per fetch_ood_digits source code",
            "Verify file and pixel hashes",
            "Image preprocessing follows tested skin model",
            "No medical synthetic OOD generation",
            "Pixel overlap0; original writer-disjoint split per receipt",
            "Digit separation not sufficient for smartphone/clinical domain shift",
            "300validation/300test from source splits",
            sha256((ROOT / "artifacts/skin_v2/ood_digits/manifest.json").read_bytes()).hexdigest(),
            "Immutable source/derived image receipts",
            "scripts/fetch_ood_digits.py with UCI source and licence",
            "Validation threshold selection→held OOD metrics only",
            "fetch_ood_digits.py; evaluate_skin_v2.py",
            "Skin ViT maximum calibrated confidence, not general semantic OODmodel",
            "AUROC/TPR/FPR",
            "ExternalclinicalOODvalidated=false; measured detector weak",
            "CC-BY4attribution; no hospital/patient claims",
        ],
    )
    profile(
        "OCR engineering rendition",
        [
            "One clean page rendered from permitted publisher text",
            "Project renderer using actual MedlinePlus source",
            "artifacts/evidence/knowledge_ocr/result.json",
            "Recorded text/image/PDF SHA",
            "Underlying permitted summary with publisher attribution",
            "Verify PaddleOCR and PDF fallback engineering path",
            "PNG/PDF + reference/observed JSON",
            "artifacts/evidence/knowledge_ocr",
            "source/text/image hashes,rendition_method,reference_text,observed_text,WER,pdfmetadata",
            "source_is_original_scan=false; WER refers to normalized word comparison",
            1,
            "Not a classification dataset",
            "One source/language/clean rendition",
            "Use only short permitted metadata/schema examples in handbook",
            "Render first650sourcechars usingArial; actualOCR invoked",
            "No manual correction of observed OCR to fake metric",
            "Whitespace normalization for WER protocol",
            "Rendition is not broad document augmentation dataset",
            "Single known source version",
            "Not independent clinical scan generalization",
            "No train/test split; one engineering smoke test",
            "image_sha256/pdf_sha256/source_text_sha256 retained",
            "Result tied to source/rendition hashes",
            "verify_knowledge_ocr with cached permitted OCRmodel assets",
            "Paddle fallback path and recognized text comparison",
            "verify_knowledge_ocr.py; parsers/paddle_ocr.py",
            "PaddleOCR; no clinical handwritten model validated",
            "WER0 on this clean page; no broad CER result",
            "No noisy/handwritten/complexlayout/VI medical scan validation",
            "Do not upload private medical records or interpret WER0 as universal accuracy",
        ],
    )
    profile(
        "Missing independent medical QA / seven-type Vietnamese gold",
        [
            "Required acceptance data, not currently available",
            "Qualified independent annotators needed",
            "No approved imported corpus reference",
            "BLOCKED",
            "Vietnamese candidate datasets require explicit reuse permission; not assumed from paper",
            "Clinicalanswercorrectness/faithfulness/ENVIentity/relation/path evaluation",
            "Not available",
            "No fabricated dataset directory",
            "Annotation protocol must define spans/codes/relations/evidence/clinicalcontext",
            "Gold reviewer identity/adjudication must be genuine",
            0,
            "Not determined",
            "Not measured",
            "No invented gold sample",
            "Not executed",
            "Not executed",
            "Protocol needed",
            "No synthetic substitution for clinical gold",
            "Future collection must define group leakage controls",
            "Cannot reuse known held outcomes as new independent gold",
            "Not created",
            "Not applicable",
            "Must be versioned when genuinely collected",
            "Acquire rights and independent annotation before import",
            "Blocked downstream positiveclinicalevaluation",
            "Acceptancecriteria in KGbacklog and provider/sourcepolicy",
            "No accepted model on this missing cohort",
            "Faithfulness/Correctness/Citation and7typeVI metrics remainnull",
            "Absence is explicitly reported, not hidden by synthetic results",
            "Rights/PHI/clinicalreview requirements apply before data collection/use",
        ],
    )
    (BOOK / "evidence/dataset_profiles.json").write_text(
        json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    sections = [
        "# Dataset profiles: 30 thuộc tính cho từng collection",
        "",
        "Inventory statistics only; no model tuning from consumed labels. Unknown/missing data are explicitly identified.",
        "",
    ]
    for p in profiles:
        sections.extend(
            [
                "## " + p["name"],
                "",
                table(
                    ["Thuộc tính", "Actual/source-bound explanation"],
                    [
                        [k, json.dumps(p[k], ensure_ascii=False) if isinstance(p[k], (dict, list)) else p[k]]
                        for k in FIELDS
                    ],
                ),
                "",
            ]
        )
    (BOOK / "DATASET_PROFILES.md").write_text("\n".join(sections), encoding="utf-8")
    # Append actual model identities and artifact roles, without treating model weights as datasets.
    models = read("artifacts/evidence/rag_models.json")
    model_rows = [
        [r["model"], r["revision"], r["license"], r["path"], "Pretrained inference asset, not a clinical approval"]
        for r in models
    ]
    ner = read(state["tasks"]["kg_ner_domain_training"]["evidence"][0])
    re_model = read(kg["relation_encoder_development"])
    model_rows += [
        [
            ner["backbone"],
            ner["backbone_revision"],
            ner["backbone_license"],
            ner["checkpoint"],
            "Fine-tuned disease/phenotype family; heldscore scope limited",
        ],
        [
            re_model["model"],
            re_model["revision"],
            re_model["licence"],
            re_model["checkpoint"],
            "Development-only Association experiment failed improvement; not graph-serving",
        ],
        [
            "urchade/gliner_multi-v2.1",
            read("artifacts/evidence/knowledge_graph/model_assets.json")["revision"],
            "Apache2.0",
            "artifacts/models/gliner-multi-v2.1",
            "Generic7label multilingual NER, no clinical certification",
        ],
        [
            "HAM10000 ViT standard20",
            state["tasks"]["skin_training_standard20"]["details"]["model_sha256"],
            "Verify pretrained/data terms separately",
            "artifacts/skin_v2/training_standard20",
            "New lesion-disjoint checkpoint; gatefail and ABSTAINED",
        ],
    ]
    append(
        "10_MACHINE_LEARNING_AND_DEEP_LEARNING.md",
        "## Model artifact identities\n\n"
        + table(["Model", "Revision / SHA", "Licence", "Local artifact", "Scope"], model_rows),
    )
    print(
        json.dumps(
            {
                "profiles": len(profiles),
                "attributes_each": 30,
                "biored_native_counts": native,
                "model_artifacts": len(model_rows),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
