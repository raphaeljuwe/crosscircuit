MATURITY="spec_only: protect-tier specification; no VLM quantization backend exercised"
def protect_tiers(circuit,default_bits=4,circuit_bits=16):
    return {"default_bits":default_bits,"circuit_bits":circuit_bits,
            "protected":[c.key() for c in circuit.components],"backend":"none","experimental":True}
