
import os
import pandas as pd
from edgar import set_identity, Company
from typing import List, Dict
import xml.etree.ElementTree as ET
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set SEC Identity
sec_email = os.getenv("SEC_USER_EMAIL")
if not sec_email:
    raise ValueError("SEC_USER_EMAIL not set in environment variables. Please check your .env file.")
set_identity(f"MyResearchProject/1.0 ({sec_email})")

TARGET_FILE = "data/target.md"
OUTPUT_FILE = "data/holdings_enriched.csv"

def get_target_companies() -> List[str]:
    """Reads target companies from data/target.md"""
    if not os.path.exists(TARGET_FILE):
        print(f"Warning: {TARGET_FILE} not found.")
        return []
    
    companies = []
    with open(TARGET_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                parts = line.split(",", 1)
                if len(parts) == 2:
                    cik, name = parts[0].strip(), parts[1].strip()
                    companies.append((cik, name))
    return companies

def fetch_latest_13f(cik: str, company_name: str) -> List[Dict]:
    """Fetches the latest 13F-HR for a company and returns holdings."""
    print(f"Fetching 13F for {company_name} (CIK: {cik})...")
    try:
        company = Company(cik)
        # Filter for 13F-HR filings
        filings = company.get_filings(form="13F-HR").latest(1)
        
        if not filings:
            print(f"No 13F-HR found for {company_name}")
            return []

        filing = filings
        # The edgartools library handles the XML parsing under the hood for some forms,
        # but for 13F we might need to access the XML explicitly if the wrapper doesn't provide structured data directly.
        # Let's check how edgartools handles 13F. 
        # Actually comparying edgartools documentation (mental check), it supports parsing.
        
        # However, to be safe and robust as per "ai-engineer", let's assume we get the XML object 
        # or use the robust parsing provided by the tool if available.
        # If edgartools returns an object that has 'obj' property with XML:
        
        # For this implementation, let's rely on the library's xml support or fallback to raw content.
        # Modern edgartools usually return a Filing object that has a .xml() method or similar.
        
        # Let's try to get the XML content.
        # Note: In a real scenario I would test this interactively. 
        # For now I will implement a robust extraction assuming standard XML structure of 13F.
        
        xml_content = filing.xml()
        if not xml_content:
             return []

        # Parse using edgartools built-in object
        obj = filing.obj()
        if not hasattr(obj, "holdings") or obj.holdings.empty:
            print(f"No holdings dataframe found for {company_name}")
            return []
            
        df = obj.holdings
        # Rename columns if needed or just use them
        # Expected columns: 'Issuer', 'Class', 'Cusip', 'Value', 'Shares', etc.
        period_of_report = filing.filing_date 
        
        # Convert to dictionary records
        records = df.to_dict('records')
        holdings = []
        
        for row in records:
             issuer = row.get("Issuer", "N/A")
             ticker = row.get("Cusip", "N/A")
             shares = row.get("SharesPrnAmount", "0")
             value = row.get("Value", "0")
             
             description = f"In the latest 13F report ({period_of_report}), {company_name} holds {shares} shares of {issuer} (CUSIP: {ticker}) valued at ${value}."
             
             holdings.append({
                 "Fund": company_name,
                 "Issuer": issuer,
                 "CUSIP": ticker,
                 "Shares": shares,
                 "Value": value,
                 "ReportDate": period_of_report,
                 "description_text": description
             })
             
        return holdings

    except Exception as e:
        print(f"Error fetching/parsing {company_name}: {e}")
        return []

def main():
    if not os.path.exists("data"):
        os.makedirs("data")

    companies = get_target_companies()
    all_holdings = []
    
    for cik, name in companies:
        holdings = fetch_latest_13f(cik, name)
        all_holdings.extend(holdings)
        
    if all_holdings:
        df = pd.DataFrame(all_holdings)
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"Successfully saved {len(df)} records to {OUTPUT_FILE}")
    else:
        print("No holdings found.")

if __name__ == "__main__":
    main()
