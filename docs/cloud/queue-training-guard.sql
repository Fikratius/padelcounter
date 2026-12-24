-- Administrator-only migration. Preserve existing claim logic and permissions.
BEGIN;
DO $migration$
DECLARE
    original text;
    revised text;
BEGIN
    SELECT pg_get_functiondef('swoosh.claim_job(text)'::regprocedure) INTO original;
    IF position('j.stage NOT IN (''train'', ''dataset'')' IN original) = 0 THEN
        RAISE EXCEPTION 'Unexpected claim_job definition; review manually';
    END IF;
    revised := replace(original, 'j.stage NOT IN (''train'', ''dataset'')', 'j.stage NOT IN (''train'', ''dataset'', ''twin_train'', ''train_and_validate'')');
    EXECUTE revised;
END;
$migration$;
COMMIT;
