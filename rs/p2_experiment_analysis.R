
library(DBI)
library(RPostgres)
library(dplyr)

con <- dbConnect(
  RPostgres::Postgres(),
  dbname = "meta",
  host = "postgres",
  port = 5432,
  user = "meta_user",
  password = "meta_pass"
)

runs <- dbReadTable(con, Id(schema="experiments", table="runs"))
metrics <- dbReadTable(con, Id(schema="experiments", table="metrics"))

cat("\n=== Runs ===\n")
print(runs %>% arrange(desc(started_at)) %>% head(10))

cat("\n=== Metrics (последние) ===\n")
print(metrics %>% arrange(desc(logged_at)) %>% head(20))

test_summary <- metrics %>%
  filter(split == "test") %>%
  group_by(run_id) %>%
  summarise(
    test_acc = max(accuracy, na.rm=TRUE),
    test_f1 = max(f1_macro, na.rm=TRUE),
    test_loss = max(loss, na.rm=TRUE)
  )

cat("\n=== Test summary ===\n")
print(test_summary)

dbDisconnect(con)
