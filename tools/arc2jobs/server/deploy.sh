#!/usr/bin/env bash
# Deploy (or redeploy) arc2-jobs: step 3 of the plan. The public API, the private dispatcher, and its 2-minute tick.
#   bash deploy.sh [api|dispatch|all]
# Needs gcp_setup.cmd done first. Safe to re-run.
set -euo pipefail
export CLOUDSDK_PYTHON="${CLOUDSDK_PYTHON:-C:\\python312\\python.exe}"
PROJECT=cellensml
REGION=us-central1
BUCKET=cellensml-arc2-jobs
API_SA=arc2-jobs-api@$PROJECT.iam.gserviceaccount.com
DSP_SA=arc2-jobs-dispatch@$PROJECT.iam.gserviceaccount.com
HERE="$(cd "$(dirname "$0")" && pwd)"
WHAT=${1:-all}

# the dispatcher hands each box its startup script and agent as metadata: ship them with the service
rm -rf "$HERE/service/_vm" && mkdir -p "$HERE/service/_vm"
cp "$HERE/vm/box-startup.sh" "$HERE/vm/box_agent.py" "$HERE/service/_vm/"

if [ "$WHAT" = api ] || [ "$WHAT" = all ]; then
  gcloud run deploy arc2-jobs-api --project "$PROJECT" --region "$REGION" --source "$HERE/service" \
    --service-account "$API_SA" --allow-unauthenticated \
    --set-env-vars "ROLE=api,JOBS_BUCKET=$BUCKET" \
    --memory 1Gi --cpu 1 --timeout 900 --concurrency 16 --max-instances 3 --min-instances 0 --quiet < /dev/null
fi
if [ "$WHAT" = dispatch ] || [ "$WHAT" = all ]; then
  gcloud run deploy arc2-jobs-dispatch --project "$PROJECT" --region "$REGION" --source "$HERE/service" \
    --service-account "$DSP_SA" --no-allow-unauthenticated \
    --set-env-vars "ROLE=dispatch,JOBS_BUCKET=$BUCKET,GCP_PROJECT=$PROJECT" \
    --memory 1Gi --cpu 1 --timeout 600 --concurrency 1 --max-instances 1 --min-instances 0 --quiet < /dev/null
  URL=$(gcloud run services describe arc2-jobs-dispatch --project "$PROJECT" --region "$REGION" \
        --format='value(status.url)' < /dev/null | tr -d '\r')
  if gcloud scheduler jobs describe arc2-jobs-tick --project "$PROJECT" --location "$REGION" > /dev/null 2>&1 < /dev/null; then
    verb=update
  else
    verb=create
  fi
  gcloud scheduler jobs "$verb" http arc2-jobs-tick --project "$PROJECT" --location "$REGION" \
    --schedule "*/2 * * * *" --time-zone "America/New_York" --uri "$URL/internal/tick" --http-method POST \
    --oidc-service-account-email "$DSP_SA" --oidc-token-audience "$URL" --attempt-deadline 600s < /dev/null
  echo "dispatcher: $URL (checked every 2 min)"
  echo "Son, once: gcloud.cmd run services add-iam-policy-binding arc2-jobs-dispatch --project $PROJECT --region $REGION --member serviceAccount:$DSP_SA --role roles/run.invoker"
fi
gcloud run services describe arc2-jobs-api --project "$PROJECT" --region "$REGION" --format='value(status.url)' < /dev/null
