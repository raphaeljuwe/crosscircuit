MATURITY="real: hook steering at named site; diagnostic-only unless verdict PASS"
def spec(site,direction,run_fn,strength=1.0):
    return {"site":site,"direction":direction,"run_fn":run_fn,"strength":strength}
