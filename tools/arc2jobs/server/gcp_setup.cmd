@echo off
rem arc2-jobs GCP setup: step 2 of the plan. Son runs it himself (it creates accounts and grants access):
rem   .\gcp_setup.cmd
rem Creates, all new and separate from arc3-jobs:
rem   gs://cellensml-arc2-jobs (us-central1, uniform access, never public)
rem   arc2-jobs-api@       objectAdmin on that bucket only (the public API)
rem   arc2-jobs-dispatch@  objectAdmin on that bucket, compute.instanceAdmin.v1 on cellensml (its code only touches
rem                        VMs labelled purpose=arc2-job), and permission to start boxes as the box accounts below
rem   arc2-box-son@, arc2-box-jack@  the accounts boxes run as: read their user's uploads, write their user's jobs,
rem                        nothing else (boxes also get a storage-only scope)
rem Safe to re-run: a "already exists" error on a create is fine.
setlocal
set P=cellensml
set B=cellensml-arc2-jobs
set OBJ=projects/_/buckets/%B%/objects
set API=serviceAccount:arc2-jobs-api@%P%.iam.gserviceaccount.com
set DSP=serviceAccount:arc2-jobs-dispatch@%P%.iam.gserviceaccount.com

call gcloud.cmd storage buckets create gs://%B% --project %P% --location us-central1 --uniform-bucket-level-access --public-access-prevention
call gcloud.cmd iam service-accounts create arc2-jobs-api --project %P% --display-name "arc2-jobs API"
call gcloud.cmd iam service-accounts create arc2-jobs-dispatch --project %P% --display-name "arc2-jobs dispatcher"
call gcloud.cmd storage buckets add-iam-policy-binding gs://%B% --member %API% --role roles/storage.objectAdmin --condition=None --format=none
call gcloud.cmd storage buckets add-iam-policy-binding gs://%B% --member %DSP% --role roles/storage.objectAdmin --condition=None --format=none
call gcloud.cmd projects add-iam-policy-binding %P% --member %DSP% --role roles/compute.instanceAdmin.v1 --condition=None --format=none

for %%U in (son jack) do (
  call gcloud.cmd iam service-accounts create arc2-box-%%U --project %P% --display-name "arc2-jobs box: %%U"
  call gcloud.cmd iam service-accounts add-iam-policy-binding arc2-box-%%U@%P%.iam.gserviceaccount.com --project %P% --member %DSP% --role roles/iam.serviceAccountUser --format=none
  call gcloud.cmd storage buckets add-iam-policy-binding gs://%B% --member serviceAccount:arc2-box-%%U@%P%.iam.gserviceaccount.com --role roles/storage.objectAdmin --condition="expression=resource.name.startsWith('%OBJ%/jobs/%%U/'),title=%%U-own-jobs,description=arc2 box VMs: own job folders" --format=none
  call gcloud.cmd storage buckets add-iam-policy-binding gs://%B% --member serviceAccount:arc2-box-%%U@%P%.iam.gserviceaccount.com --role roles/storage.objectViewer --condition="expression=resource.name.startsWith('%OBJ%/uploads/%%U/'),title=%%U-read-uploads,description=arc2 box VMs: own uploads - read only" --format=none
)
echo arc2-jobs setup done. Next (step 3): bash deploy.sh
endlocal
