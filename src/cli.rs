use crate::error::{GzippyError, GzippyResult};
use crate::format::CompressionFormat;
use std::env;

#[derive(Debug, Clone)]
pub struct GzippyArgs {
    pub files: Vec<String>,
    pub compression_level: u8,
    pub block_size: usize,
    /// TRUE only when the user actually passed `-b`/`--blocksize`. `block_size` carries a
    /// 128 KiB default, so the value alone cannot distinguish "user asked for 131072" from
    /// "never asked" — and the parallel grid must keep its computed default in the latter
    /// case or every existing output changes. See `compress::pipelined::pipelined_block_size`.
    pub block_size_explicit: bool,
    pub processes: usize,
    pub decompress: bool,
    pub test: bool,
    pub list: bool,
    pub stdout: bool,
    pub keep: bool,
    pub force: bool,
    pub quiet: bool,
    pub verbose: bool,
    pub verbosity: u8,
    pub recursive: bool,
    pub independent: bool,
    pub suffix: String,
    pub format: CompressionFormat,
    pub help: bool,
    pub version: bool,
    pub license: bool,
    pub rsyncable: bool,
    pub no_name: bool,
    pub no_time: bool,
    pub name: bool,
    /// TRUE only when the user actually passed `-N`/`--name`. `name` defaults
    /// to TRUE (compression stores the original name by default), so `name`
    /// alone cannot distinguish "user asked for name restoration" from "never
    /// asked" — and on decompression only an explicit `-N` consults the gzip
    /// FNAME header; plain `-d` derives the output name from the on-disk
    /// filename (gzip contract, issue #268). See
    /// `decompress::io::get_output_filename`. Same pattern as
    /// `block_size_explicit`, which has the identical default-true problem.
    pub name_explicit: bool,
    pub time: bool,
    pub comment: Option<String>,
    pub alias: Option<String>,
    pub huffman: bool,
    pub rle: bool,
    pub synchronous: bool,
    pub best: bool,
    pub fast: bool,
    pub analyze: bool,
    pub analyze_full: bool,
    pub build_index: bool,
    pub seek: Option<u64>,
    pub index_file: Option<String>,
    pub index_interval: usize,
    pub zopfli_iterations: Option<u32>,
    pub zopfli_no_split: bool,
    pub zopfli_split_max: Option<u32>,
    /// `--tune <spec>` — L1 fast-path matchfinder config override, parsed by
    /// `compress::deflate::parse::fast::tune::parse_spec`. ONLY recognized
    /// when the crate is built with the `l1-tune` feature (a measurement/dev
    /// knob, never the production path); the arg-parse loop below gates
    /// recognition on `#[cfg(feature = "l1-tune")]`, so a feature-off build
    /// falls through to the unrecognized-option error automatically. Replaces
    /// the `GZIPPY_L1TUNE_*` env-var pile as the sweep driver's channel —
    /// see `fulcrum l1search` (fulcrum repo), which shells out to an
    /// l1-tune-built gzippy with this flag per candidate config.
    #[cfg(feature = "l1-tune")]
    pub tune: Option<String>,
}

impl Default for GzippyArgs {
    fn default() -> Self {
        GzippyArgs {
            files: Vec::new(),
            compression_level: 6,
            block_size: 128 * 1024, // 128KB
            block_size_explicit: false,
            processes: num_cpus::get().max(1),
            decompress: false,
            test: false,
            list: false,
            stdout: false,
            keep: false,
            force: false,
            quiet: false,
            verbose: false,
            verbosity: 0,
            recursive: false,
            independent: false,
            suffix: ".gz".to_string(),
            format: CompressionFormat::Gzip,
            help: false,
            version: false,
            license: false,
            rsyncable: false,
            no_name: false,
            no_time: false,
            name: true,
            name_explicit: false,
            time: true,
            comment: None,
            alias: None,
            huffman: false,
            rle: false,
            synchronous: false,
            best: false,
            fast: false,
            analyze: false,
            analyze_full: false,
            build_index: false,
            seek: None,
            index_file: None,
            index_interval: 4 * 1024 * 1024, // 4 MB default
            zopfli_iterations: None,
            zopfli_no_split: false,
            zopfli_split_max: None,
            #[cfg(feature = "l1-tune")]
            tune: None,
        }
    }
}

impl GzippyArgs {
    pub fn parse() -> GzippyResult<Self> {
        let mut args = GzippyArgs::default();
        let mut argv: Vec<String> = env::args().collect();
        argv.remove(0); // Remove program name

        // Check for environment variables first
        if let Ok(gzip_env) = env::var("GZIP") {
            let gzip_args = parse_env_args(&gzip_env);
            argv.splice(0..0, gzip_args);
        }

        if let Ok(pigz_env) = env::var("PIGZ") {
            let pigz_args = parse_env_args(&pigz_env);
            argv.splice(0..0, pigz_args);
        }

        let mut i = 0;
        let mut in_options = true;

        while i < argv.len() {
            let arg = &argv[i];

            if !in_options || !arg.starts_with('-') {
                args.files.push(arg.clone());
                i += 1;
                continue;
            }

            if arg == "--" {
                in_options = false;
                i += 1;
                continue;
            }

            if arg == "-" {
                args.files.push(arg.clone());
                i += 1;
                continue;
            }

            // Parse long options
            if arg.starts_with("--") {
                match arg.as_str() {
                    "--help" => args.help = true,
                    "--version" => args.version = true,
                    "--license" => args.license = true,
                    "--decompress" | "--uncompress" => args.decompress = true,
                    "--test" => args.test = true,
                    "--list" => args.list = true,
                    "--stdout" | "--to-stdout" => args.stdout = true,
                    "--keep" => args.keep = true,
                    "--force" => args.force = true,
                    "--quiet" | "--silent" => {
                        args.quiet = true;
                        args.verbose = false;
                        args.verbosity = 0;
                    }
                    "--verbose" => {
                        args.verbose = true;
                        args.quiet = false;
                        args.verbosity = 2;
                    }
                    "--recursive" => args.recursive = true,
                    "--independent" => args.independent = true,
                    "--zlib" => {
                        args.format = CompressionFormat::Zlib;
                        args.suffix = ".zz".to_string();
                    }
                    "--zip" => {
                        args.format = CompressionFormat::Zip;
                        args.suffix = ".zip".to_string();
                    }
                    "--rsyncable" => args.rsyncable = true,
                    "--no-name" => {
                        args.no_name = true;
                        args.name = false;
                        args.name_explicit = false;
                        args.no_time = true;
                        args.time = false;
                    }
                    "--no-time" => {
                        args.no_time = true;
                        args.time = false;
                    }
                    "--name" => {
                        args.name = true;
                        args.no_name = false;
                        args.name_explicit = true;
                        args.time = true;
                        args.no_time = false;
                    }
                    "--time" => {
                        args.time = true;
                        args.no_time = false;
                    }
                    "--huffman" => args.huffman = true,
                    "--rle" => args.rle = true,
                    "--synchronous" => args.synchronous = true,
                    "--best" => {
                        args.best = true;
                        args.compression_level = 9;
                    }
                    "--fast" => {
                        args.fast = true;
                        args.compression_level = 1;
                    }
                    // Ultra compression: level 11. NOTE: -11 alone does NOT
                    // route to the zopfli/crown engine — it falls through to
                    // the pure-Rust near-optimal DEFLATE parse tier, same as
                    // any other level. Only an explicit -F/-I/-J tuning flag
                    // forces the zopfli encoder (see `explicit_zopfli` in
                    // compress/mod.rs).
                    "--ultra" => {
                        args.compression_level = 11;
                    }
                    // Maximum compression: libdeflate L12 (near-zopfli at reasonable speed)
                    "--max" => {
                        args.compression_level = 12;
                    }
                    "--no-block-split" => args.zopfli_no_split = true,
                    "--analyze" => args.analyze = true,
                    "--full" => args.analyze_full = true,
                    "--index" => args.build_index = true,
                    _ => {
                        // Handle options with values
                        if let Some(value) = arg.strip_prefix("--level=") {
                            args.compression_level = parse_compression_level(value)?;
                        } else if let Some(value) = arg.strip_prefix("--blocksize=") {
                            args.block_size = parse_block_size(value)?;
                            args.block_size_explicit = true;
                        } else if let Some(value) = arg.strip_prefix("--processes=") {
                            args.processes = value.parse().map_err(|_| {
                                GzippyError::invalid_argument(format!(
                                    "Invalid processes: {}",
                                    value
                                ))
                            })?;
                        } else if let Some(value) = arg.strip_prefix("--suffix=") {
                            args.suffix = value.to_string();
                        } else if let Some(value) = arg.strip_prefix("--comment=") {
                            args.comment = Some(value.to_string());
                        } else if let Some(value) = arg.strip_prefix("--alias=") {
                            args.alias = Some(value.to_string());
                        } else if let Some(value) = arg.strip_prefix("--seek=") {
                            args.seek = Some(value.parse::<u64>().map_err(|_| {
                                GzippyError::invalid_argument(format!(
                                    "Invalid seek offset: {}",
                                    value
                                ))
                            })?);
                        } else if let Some(value) = arg.strip_prefix("--index-file=") {
                            args.index_file = Some(value.to_string());
                        } else if let Some(value) = arg.strip_prefix("--index-interval=") {
                            args.index_interval = value.parse().map_err(|_| {
                                GzippyError::invalid_argument(format!(
                                    "Invalid index interval: {}",
                                    value
                                ))
                            })?;
                        } else if let Some(value) = arg.strip_prefix("--zopfli-iterations=") {
                            args.zopfli_iterations = Some(value.parse().map_err(|_| {
                                GzippyError::invalid_argument(format!(
                                    "Invalid zopfli iterations: {}",
                                    value
                                ))
                            })?);
                        } else if let Some(value) = arg.strip_prefix("--block-split-max=") {
                            args.zopfli_split_max = Some(value.parse().map_err(|_| {
                                GzippyError::invalid_argument(format!(
                                    "Invalid block split max: {}",
                                    value
                                ))
                            })?);
                        } else if let Some(_value) = arg.strip_prefix("--tune=") {
                            #[cfg(feature = "l1-tune")]
                            {
                                args.tune = Some(_value.to_string());
                            }
                            #[cfg(not(feature = "l1-tune"))]
                            {
                                // A build without the dev-only l1-tune feature
                                // must reject --tune exactly like any other
                                // unknown long option (getopt_long prints the
                                // token as typed: "unrecognized option
                                // '--tune=x'") + try_help line (Usage).
                                return Err(GzippyError::Usage(format!(
                                    "unrecognized option '{}'",
                                    arg
                                )));
                            }
                        } else if arg == "--level"
                            || arg == "--blocksize"
                            || arg == "--processes"
                            || arg == "--suffix"
                            || arg == "--comment"
                            || arg == "--alias"
                            || arg == "--seek"
                            || arg == "--index-file"
                            || arg == "--index-interval"
                            || arg == "--zopfli-iterations"
                            || arg == "--block-split-max"
                            || (cfg!(feature = "l1-tune") && arg == "--tune")
                        {
                            // These require the next argument
                            if i + 1 >= argv.len() {
                                // GNU getopt_long: `option '--suffix' requires
                                // an argument` (probed) + try_help (Usage).
                                return Err(GzippyError::Usage(format!(
                                    "option '{}' requires an argument",
                                    arg
                                )));
                            }
                            i += 1;
                            let value = &argv[i];

                            match arg.as_str() {
                                "--level" => {
                                    args.compression_level = parse_compression_level(value)?
                                }
                                "--blocksize" => {
                                    args.block_size = parse_block_size(value)?;
                                    args.block_size_explicit = true;
                                }
                                "--processes" => {
                                    args.processes = value.parse().map_err(|_| {
                                        GzippyError::invalid_argument(format!(
                                            "Invalid processes: {}",
                                            value
                                        ))
                                    })?
                                }
                                "--suffix" => args.suffix = value.to_string(),
                                "--comment" => args.comment = Some(value.to_string()),
                                "--alias" => args.alias = Some(value.to_string()),
                                "--seek" => {
                                    args.seek = Some(value.parse::<u64>().map_err(|_| {
                                        GzippyError::invalid_argument(format!(
                                            "Invalid seek offset: {}",
                                            value
                                        ))
                                    })?)
                                }
                                "--index-file" => args.index_file = Some(value.to_string()),
                                "--index-interval" => {
                                    args.index_interval = value.parse().map_err(|_| {
                                        GzippyError::invalid_argument(format!(
                                            "Invalid index interval: {}",
                                            value
                                        ))
                                    })?
                                }
                                "--zopfli-iterations" => {
                                    args.zopfli_iterations = Some(value.parse().map_err(|_| {
                                        GzippyError::invalid_argument(format!(
                                            "Invalid zopfli iterations: {}",
                                            value
                                        ))
                                    })?)
                                }
                                "--block-split-max" => {
                                    args.zopfli_split_max = Some(value.parse().map_err(|_| {
                                        GzippyError::invalid_argument(format!(
                                            "Invalid block split max: {}",
                                            value
                                        ))
                                    })?)
                                }
                                #[cfg(feature = "l1-tune")]
                                "--tune" => args.tune = Some(value.to_string()),
                                _ => unreachable!(),
                            }
                        } else {
                            // GNU getopt_long's exact line + try_help's
                            // trailing line + exit 1 (Usage variant;
                            // gzip.c:315-319, probed: `gzip --bar` prints
                            // "unrecognized option '--bar'" then the Try
                            // line and exits 1).
                            return Err(GzippyError::Usage(format!(
                                "unrecognized option '{}'",
                                arg
                            )));
                        }
                    }
                }
            } else {
                // Parse short options
                let chars: Vec<char> = arg.chars().collect();
                let mut j = 1; // Skip the initial '-'

                while j < chars.len() {
                    match chars[j] {
                        'h' => args.help = true,
                        'V' => args.version = true,
                        'L' => args.license = true,
                        'd' => args.decompress = true,
                        't' => args.test = true,
                        'l' => args.list = true,
                        'c' => args.stdout = true,
                        'k' => args.keep = true,
                        'f' => args.force = true,
                        'q' => {
                            args.quiet = true;
                            args.verbose = false;
                            args.verbosity = 0;
                        }
                        'v' => {
                            args.verbose = true;
                            args.quiet = false;
                            args.verbosity = args.verbosity.saturating_add(1);
                        }
                        'r' => args.recursive = true,
                        'i' => args.independent = true,
                        'z' => {
                            args.format = CompressionFormat::Zlib;
                            args.suffix = ".zz".to_string();
                        }
                        'K' => {
                            args.format = CompressionFormat::Zip;
                            args.suffix = ".zip".to_string();
                        }
                        'R' => args.rsyncable = true,
                        'n' => {
                            args.no_name = true;
                            args.name = false;
                            args.name_explicit = false;
                            args.no_time = true;
                            args.time = false;
                        }
                        'N' => {
                            args.name = true;
                            args.no_name = false;
                            args.name_explicit = true;
                            args.time = true;
                            args.no_time = false;
                        }
                        'H' => args.huffman = true,
                        'U' => args.rle = true,
                        'Y' => args.synchronous = true,
                        'm' => {
                            args.no_time = true;
                            args.time = false;
                        }
                        'M' => {
                            args.time = true;
                            args.no_time = false;
                        }
                        '0'..='9' => {
                            // Consume ALL consecutive digits so a multi-digit level
                            // (`-10`/`-11`/`-12`) parses as ONE number. Previously each
                            // digit was its own single-digit level flag, so `-12` set
                            // level 1 then 2 (last-wins) and `-10` set level 0 (stored) —
                            // levels 10-12 were unreachable via the `-N` short form.
                            let start = j;
                            while j + 1 < chars.len() && chars[j + 1].is_ascii_digit() {
                                j += 1;
                            }
                            let num: String = chars[start..=j].iter().collect();
                            args.compression_level = parse_compression_level(&num)?;
                        }
                        'I' => args.zopfli_no_split = true,
                        'b' | 'p' | 'S' | 'C' | 'A' | 'F' | 'J' => {
                            // Save the option character before potentially modifying j
                            let opt_char = chars[j];

                            // These require values
                            let value = if j + 1 < chars.len() {
                                // Value is attached to the option
                                let value_str: String = chars[j + 1..].iter().collect();
                                j = chars.len(); // Skip the rest of the characters
                                value_str
                            } else {
                                // Value is the next argument
                                if i + 1 >= argv.len() {
                                    // GNU getopt: `option requires an
                                    // argument -- 'S'` (probed) + try_help.
                                    return Err(GzippyError::Usage(format!(
                                        "option requires an argument -- '{}'",
                                        opt_char
                                    )));
                                }
                                i += 1;
                                argv[i].clone()
                            };

                            match opt_char {
                                'b' => {
                                    args.block_size = parse_block_size(&value)?;
                                    args.block_size_explicit = true;
                                }
                                'p' => {
                                    args.processes = value.parse().map_err(|_| {
                                        GzippyError::invalid_argument(format!(
                                            "Invalid processes: {}",
                                            value
                                        ))
                                    })?
                                }
                                'S' => args.suffix = value,
                                'C' => args.comment = Some(value),
                                'A' => args.alias = Some(value),
                                'F' => {
                                    args.zopfli_iterations = Some(value.parse().map_err(|_| {
                                        GzippyError::invalid_argument(format!(
                                            "Invalid iterations: {}",
                                            value
                                        ))
                                    })?)
                                }
                                'J' => {
                                    args.zopfli_split_max = Some(value.parse().map_err(|_| {
                                        GzippyError::invalid_argument(format!(
                                            "Invalid block split max: {}",
                                            value
                                        ))
                                    })?)
                                }
                                _ => unreachable!(),
                            }
                        }
                        _ => {
                            // GNU getopt: `gzip -Q` prints `invalid option
                            // -- 'Q'` (probed) + the try_help line (Usage).
                            return Err(GzippyError::Usage(format!(
                                "invalid option -- '{}'",
                                chars[j]
                            )));
                        }
                    }
                    j += 1;
                }
            }

            i += 1;
        }

        // Validate and adjust settings
        if args.processes == 0 {
            args.processes = 1;
        }

        // Level 0: no compression (store)
        // Levels 1-9: gzip compatible
        // Levels 10-12: ultra compression (libdeflate high levels)
        if args.compression_level > 12 {
            return Err(GzippyError::InvalidLevel(args.compression_level));
        }

        if args.block_size < 1024 {
            return Err(GzippyError::InvalidBlockSize(
                "Block size must be at least 1K".to_string(),
            ));
        }

        if let Some(iters) = args.zopfli_iterations {
            if iters == 0 || iters > i32::MAX as u32 {
                return Err(GzippyError::invalid_argument(format!(
                    "Invalid zopfli iterations: {} (must be 1..={})",
                    iters,
                    i32::MAX
                )));
            }
        }

        if args.index_interval == 0 {
            return Err(GzippyError::invalid_argument(
                "Index interval must be at least 1 byte".to_string(),
            ));
        }

        Ok(args)
    }
}

fn parse_env_args(env_str: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut current_arg = String::new();
    let mut in_quotes = false;
    for ch in env_str.chars() {
        match ch {
            '"' => in_quotes = !in_quotes,
            ' ' | '\t' if !in_quotes => {
                if !current_arg.is_empty() {
                    args.push(current_arg.clone());
                    current_arg.clear();
                }
            }
            _ => current_arg.push(ch),
        }
    }

    if !current_arg.is_empty() {
        args.push(current_arg);
    }

    args
}

fn parse_compression_level(value: &str) -> GzippyResult<u8> {
    let level: u8 = value.parse().map_err(|_| {
        GzippyError::invalid_argument(format!("Invalid compression level: {}", value))
    })?;

    if level > 12 {
        return Err(GzippyError::InvalidLevel(level));
    }

    Ok(level)
}

fn parse_block_size(value: &str) -> GzippyResult<usize> {
    let value = value.to_lowercase();

    if value.is_empty() {
        return Err(GzippyError::InvalidBlockSize(
            "Empty block size".to_string(),
        ));
    }

    let (num_str, multiplier) = if value.ends_with('k') {
        (&value[..value.len() - 1], 1024)
    } else if value.ends_with('m') {
        (&value[..value.len() - 1], 1024 * 1024)
    } else if value.ends_with('g') {
        (&value[..value.len() - 1], 1024 * 1024 * 1024)
    } else {
        // pigz(1): "-b, --blocksize mmm — Set compression block size to mmmK".
        // A BARE number is KIBIBYTES — pigz's documented unit (issue #304).
        // This used to be bytes, which silently gave a pigz script's `-b 4096`
        // (4 MiB there) a 1024x smaller block grid. The explicit k/m/g
        // suffixes above are a gzippy extension.
        (value.as_str(), 1024)
    };

    let num: usize = num_str
        .parse()
        .map_err(|_| GzippyError::InvalidBlockSize(format!("Invalid block size: {}", value)))?;

    num.checked_mul(multiplier)
        .ok_or_else(|| GzippyError::InvalidBlockSize(format!("Block size too large: {}", value)))
}
