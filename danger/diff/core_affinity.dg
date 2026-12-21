fn ids() -> String {
    match core_affinity::get_core_ids() {
        None => "none".to_string(),
        Some(ids) => ids.iter().map(|core| core.id.to_string()).collect::<Vec<String>>().join(","),
    }
}

fn main() {
    println!("ids {}", ids());
    let first = core_affinity::get_core_ids().and_then(|ids| ids.first().copied());
    if let Some(core) = first {
        println!("set {}", core_affinity::set_for_current(core));
        println!("pinned {}", ids() == core.id.to_string());
    }
}
