# Convert the four Rieth et al. (2017) TEP .RData files to column-major float32 binaries that numpy can memory-map.
# Usage: Rscript experiments/convert_tep.R   (reads data/raw/tep_rieth2017, writes data/derived/tep_rieth2017)
# Output per file: <name>.f32 (ncol blocks of nrow float32 values, one block per column) and <name>.json (columns, nrow).
# Every column is numeric in the source; float32 keeps ~7 significant digits, more than the simulator's 3-decimal output.
args <- commandArgs(trailingOnly = FALSE)
root <- normalizePath(file.path(dirname(sub("--file=", "", args[grep("--file=", args)])), ".."))
src <- file.path(root, "data/raw/tep_rieth2017")
dst <- file.path(root, "data/derived/tep_rieth2017")
dir.create(dst, recursive = TRUE, showWarnings = FALSE)
for (f in sort(list.files(src, pattern = "\\.RData$"))) {
  e <- new.env()
  obj <- load(file.path(src, f), envir = e)
  stopifnot(length(obj) == 1)
  df <- e[[obj]]
  stopifnot(is.data.frame(df), all(vapply(df, is.numeric, TRUE)))
  name <- sub("\\.RData$", "", f)
  con <- file(file.path(dst, paste0(name, ".f32")), "wb")
  for (col in names(df)) writeBin(as.numeric(df[[col]]), con, size = 4)
  close(con)
  writeLines(sprintf('{"object": "%s", "nrow": %d, "columns": [%s]}', obj, nrow(df),
                     paste0('"', names(df), '"', collapse = ", ")), file.path(dst, paste0(name, ".json")))
  cat(f, obj, nrow(df), ncol(df), "\n")
  rm(e, df); invisible(gc())
}
