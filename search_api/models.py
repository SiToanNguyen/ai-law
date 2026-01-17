# search_api/models.py
from django.db import models
from pgvector.django import VectorField

class LegalStatute(models.Model):
    law_name = models.CharField(max_length=100)
    section = models.CharField(max_length=500)
    content = models.TextField()
    embedding = VectorField(dimensions=384) 
    official_url = models.URLField(max_length=500)
    class Meta:
        unique_together = ('law_name', 'section')

    def __str__(self):
        return f"{self.law_name} {self.section}"