"""Conservative eligibility gate for cloud-generated training candidates."""
def assess(report):
    reasons=[]
    diagnostics=report.get("diagnostics") or {}
    if not diagnostics.get("observed",0):
        reasons.append("no_ball_observations")
    if not report.get("rallies",0):
        reasons.append("no_rallies")
    if report.get("calibrationTransferred") or not report.get("calibrationCertified",False):
        reasons.append("uncertified_calibration")
    if not report.get("scoreCertified",False):
        reasons.append("uncertified_score")
    return {"status":"diagnostic" if reasons else "review_required",
            "reasons":reasons,"trainingEligible":False}
