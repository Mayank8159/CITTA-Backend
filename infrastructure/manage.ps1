param([ValidateSet('local','review','deploy','rollback','cleanup')][string]$Action='local',[string]$Region='ap-southeast-2',[string]$Function,[string]$Version)
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '..')
switch ($Action) {
 'local' {
  sam validate --lint -t infrastructure/template.yaml --region $Region
  if ($LASTEXITCODE) {throw 'Validation failed'}
  sam build -t infrastructure/template.yaml
  if ($LASTEXITCODE) {throw 'Build failed'}
  sam local invoke Inference -e infrastructure/event.json
 }
 'review' {python infrastructure/prices.py; aws sts get-caller-identity --region $Region}
 'deploy' {sam deploy --guided --region $Region --stack-name citta --confirm-changeset --resolve-image-repos --capabilities CAPABILITY_IAM}
 'rollback' {
  if (!$Function -or $Version -notmatch '^[0-9]+$') {throw 'Specify function and prior numeric version'}
  aws lambda update-alias --region $Region --function-name $Function --name live --function-version $Version
 }
 'cleanup' {sam delete --stack-name citta --region $Region}
}
if ($LASTEXITCODE) {throw 'Command failed'}