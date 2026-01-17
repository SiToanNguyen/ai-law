# search_api/management/commands/refresh_laws.py
from django.core.management.base import BaseCommand
from search_api.models import LegalStatute
from ingest import run_ingestion

class Command(BaseCommand):
    help = "Clears the database and runs the ingestion script"

    def handle(self, *args, **options):
        self.stdout.write("Deleting old records...")
        LegalStatute.objects.all().delete()
        
        self.stdout.write("Starting fresh ingestion...")
        run_ingestion()
        
        self.stdout.write(self.style.SUCCESS("Database successfully refreshed!"))