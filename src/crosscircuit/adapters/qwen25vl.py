class Qwen25VLAdapter:
    """
    Real VLM boundary: vision tower + merger + LM hook sites.
    Wire frozen AtP, SAE, causal, steering, and LoRA producers here.
    """
    def __init__(self, model_id):
        self.name = model_id

    def _todo(self, *args, **kwargs):
        raise NotImplementedError(
            "wire frozen rest-mechinterp producers; see docs/DAY1.md"
        )

    discover = _todo
    evaluate_records = _todo
    apply_action = _todo
    save_checkpoint = _todo