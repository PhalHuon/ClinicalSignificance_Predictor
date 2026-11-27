import numpy as np
import pandas as pd
import os
import requests 
import zipfile 
import urllib.request

CLINVAR_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"

PROTEIN_URL = "https://rest.uniprot.org/uniprotkb/stream?compressed=true&format=fasta&query=%28organism_id%3A9606%29+AND+%28reviewed%3Atrue%29"

clinvar = pd.read_csv("data/variant_summary.txt.gz", sep='\t', usecols=['Type', 'Name', 'GeneSymbol', 'ClinicalSignificance', 'ReviewStatus', 'Assembly', 'VariationID'], low_memory=False)

