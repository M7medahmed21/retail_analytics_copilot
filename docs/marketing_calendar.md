# Update marketing calendar to include a note

@"

# Northwind Marketing Calendar (1997)

**Note**: While documents reference 1997, the actual database contains data from 2012-2023.
Campaign dates are mapped to 2017 for queries.

## Summer Beverages 1997

- Dates: 1997-06-01 to 1997-06-30 (mapped to 2017-06-01 to 2017-06-30)
- Notes: Focus on Beverages and Condiments.

## Winter Classics 1997

- Dates: 1997-12-01 to 1997-12-31 (mapped to 2017-12-01 to 2017-12-31)
- Notes: Push Dairy Products and Confections for holiday gifting.
  "@ | Out-File -FilePath "docs/marketing_calendar.md" -Encoding utf8 -Force
