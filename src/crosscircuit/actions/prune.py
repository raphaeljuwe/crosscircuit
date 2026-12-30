MATURITY="experimental: circuit mask spec real; structural weight zeroing not validated on VLM"
def mask_spec(circuit):
    keep=[c.key() for c in circuit.components]
    return {"keep":keep,"mask_non_circuit":True,"reloadable":False,"note":"mask only; do not export as pruned checkpoint"}
