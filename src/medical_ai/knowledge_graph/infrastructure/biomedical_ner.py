"""Local biomedical token NER, with original character offsets and bounded overlapping windows."""

from medical_ai.knowledge_graph.domain.models import Mention
from medical_ai.rag.application.clinical_safety import MedicalSafetyGate


class BiomedicalTokenNer:
    def __init__(self, path, *, revision, device="cpu", max_length=256, stride=64):
        self.path, self.revision, self.device = path, revision, device
        self.max_length, self.stride = max_length, stride
        self._model = self._tokenizer = None

    def extract(self, text):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        if MedicalSafetyGate.has_untrusted_instruction(text):
            return []
        if self._model is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
            self._model = (
                AutoModelForTokenClassification.from_pretrained(self.path, local_files_only=True).to(self.device).eval()
            )
        encoded = self._tokenizer(
            text,
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            truncation=True,
            max_length=self.max_length,
            stride=self.stride,
            padding=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        encoded.pop("overflow_to_sample_mapping", None)
        found = {}
        with torch.inference_mode():
            for index in range(0, len(offsets), 16):
                logits = self._model(
                    **{key: value[index : index + 16].to(self.device) for key, value in encoded.items()}
                ).logits
                probabilities = logits.softmax(-1).cpu()
                for spans, predictions, scores in zip(
                    offsets[index : index + 16],
                    probabilities.argmax(-1).tolist(),
                    probabilities.max(-1).values.tolist(),
                    strict=True,
                ):
                    current = None

                    def finish(current):
                        if current:
                            start, end, values = current
                            found[(start, end)] = Mention(
                                surface=text[start:end],
                                start=start,
                                end=end,
                                entity_type="Disease",
                                confidence=sum(values) / len(values),
                                extractor_revision=self.revision,
                            )

                    for (start, end), tag, score in zip(spans, predictions, scores, strict=True):
                        if start == end:
                            continue
                        if tag == 0:
                            finish(current)
                            current = None
                        elif tag == 1 or current is None:
                            finish(current)
                            current = (start, end, [score])
                        else:
                            current = (current[0], end, [*current[2], score])
                    finish(current)
        # Prefer a complete window prediction over a contained partial boundary prediction.
        values = sorted(found.values(), key=lambda m: (-(m.end - m.start), m.start))
        selected = []
        for mention in values:
            if not any(old.start <= mention.start and mention.end <= old.end for old in selected):
                selected.append(mention)
        return sorted(selected, key=lambda m: (m.start, m.end))


class BiomedicalNerEnsemble:
    def __init__(self, generic, specialist):
        self.generic, self.specialist = generic, specialist
        self.revision = generic.revision + "+" + specialist.revision

    def extract(self, text):
        general = self.generic.extract(text)
        disease = self.specialist.extract(text)
        # Generic symptom typing is retained on exact shared spans; the specialist label is a coarse family.
        symptom_spans = {(m.start, m.end) for m in general if m.entity_type == "Symptom"}
        result = [m for m in general if m.entity_type != "Disease"]
        result += [m for m in disease if (m.start, m.end) not in symptom_spans]
        return sorted(result, key=lambda m: (m.start, m.end, m.entity_type))
