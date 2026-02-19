import pandas

def isTabelNull(tabel : pandas.DataFrame):
  """
  Return Null tabel w Desc Sort
  """
  # Calculate Nulls
  unfilter = tabel.isnull().sum()
  # Filter
  tabular = unfilter[unfilter > 0]
  # Sort Desc
  tabular = tabular.sort_values(ascending=False)
  # Return
  return tabular.to_frame(name="Total")