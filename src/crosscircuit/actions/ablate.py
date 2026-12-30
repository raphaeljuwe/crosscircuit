MATURITY="real: hook ablation (zero or mean) at named site; diagnostic-only unless PASS"
def spec(site,run_fn,mean=None):
    return {"site":site,"run_fn":run_fn,"direction":mean}
