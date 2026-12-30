// Power Query (M) - load every Keystone CSV from one folder parameter.
// 1. Home > Manage Parameters > New: name = KeystoneFolder, type = Text,
//    value = the full path to powerbi/data (e.g. C:\keystone\powerbi\data\)
// 2. New Source > Blank Query > Advanced Editor > paste one block per table
//    (or duplicate this query and change FileName).

let
    FileName   = "fact_risk_score.csv",
    Source     = Csv.Document(
                    File.Contents(KeystoneFolder & FileName),
                    [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted   = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed      = Table.TransformColumnTypes(Promoted, {
                    {"package_key", Int64.Type}, {"p_dormant", type number},
                    {"impact", type number}, {"kfi", type number}, {"kfi_rank", Int64.Type},
                    {"tier", type text}, {"lens", type text},
                    {"direct_dependents", Int64.Type}, {"transitive_dependents", Int64.Type},
                    {"downstream_downloads", Int64.Type}, {"pagerank", type number},
                    {"days_since_last", type number}, {"rel_last_365d", Int64.Type},
                    {"n_flags", Int64.Type}, {"n_vulns_latest", Int64.Type}},
                    "en-US")
in
    Typed

// Generic loader used for the other tables (types inferred, then fixed in the model):
// let
//     Source   = Csv.Document(File.Contents(KeystoneFolder & "dim_package.csv"),
//                             [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
//     Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true])
// in
//     Promoted
