use agent_skills::SkillSummary;
use serde::Serialize;
use std::{path::Path, sync::Arc};
use util::rel_path::RelPath;

pub const RULES_FILE_NAMES: &[&str] = &[
    ".rules",
    ".cursorrules",
    ".windsurfrules",
    ".clinerules",
    ".github/copilot-instructions.md",
    "AGENT.md",
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
];

#[derive(Default, Debug, Clone, Eq, PartialEq, Serialize)]
pub struct ProjectContext {
    pub worktrees: Vec<WorktreeContext>,
    /// Whether any worktree has a rules_file. Provided as a field because handlebars can't do this.
    pub has_rules: bool,
    pub os: String,
    pub arch: String,
    // Similarly to `has_rules`, `has_skills` is a derived flag exposed
    // to the handlebars template (which can't do
    // `!skills.is_empty()`). These are `pub(crate)` so the only way to
    // set them from outside is via `with_skills`, which keeps the two
    // fields in sync.
    pub(crate) skills: Vec<SkillSummary>,
    pub(crate) has_skills: bool,
}

impl ProjectContext {
    pub fn new(worktrees: Vec<WorktreeContext>) -> Self {
        let has_rules = worktrees
            .iter()
            .any(|worktree| worktree.rules_file.is_some());
        Self {
            worktrees,
            has_rules,
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            skills: Vec::new(),
            has_skills: false,
        }
    }

    // Hidden skills (`disable_model_invocation: true`) and any skills
    // dropped to fit the catalog description budget are excluded
    // upstream by `select_catalog_skills` in `agent.rs`, which already
    // returns only catalog `SkillSummary` values.
    pub fn with_skills(mut self, skills: Vec<SkillSummary>) -> Self {
        self.has_skills = !skills.is_empty();
        self.skills = skills;
        self
    }

    pub fn skills(&self) -> &[SkillSummary] {
        &self.skills
    }

    pub fn has_skills(&self) -> bool {
        self.has_skills
    }

    /// Returns a copy of this context whose `rules_file` entries and project-local
    /// skills are restricted to worktrees accepted by `include_root`.
    ///
    /// All worktree entries remain listed so tools still see every workspace root,
    /// and global or built-in skills outside excluded worktrees are preserved.
    pub fn scoped_for_rules(&self, include_root: impl Fn(&Path) -> bool) -> Self {
        let worktree_flags: Vec<(&Path, bool)> = self
            .worktrees
            .iter()
            .map(|worktree| (worktree.abs_path.as_ref(), include_root(&worktree.abs_path)))
            .collect();

        let worktrees: Vec<WorktreeContext> = self
            .worktrees
            .iter()
            .zip(worktree_flags.iter().map(|(_, included)| *included))
            .map(|(worktree, included)| WorktreeContext {
                root_name: worktree.root_name.clone(),
                abs_path: worktree.abs_path.clone(),
                rules_file: if included {
                    worktree.rules_file.clone()
                } else {
                    None
                },
            })
            .collect();
        let has_rules = worktrees
            .iter()
            .any(|worktree| worktree.rules_file.is_some());

        let skills: Vec<SkillSummary> = self
            .skills
            .iter()
            .filter(|skill| {
                let skill_path = Path::new(&skill.location);
                // Match against the most specific enclosing worktree root so nested
                // worktrees resolve unambiguously; skills outside all worktrees
                // (e.g. global ~/.agents/skills or built-in skills) are always kept.
                let matched_worktree = worktree_flags
                    .iter()
                    .filter(|(root, _)| skill_path.starts_with(root))
                    .max_by_key(|(root, _)| root.components().count());
                matched_worktree.is_none_or(|(_, included)| *included)
            })
            .cloned()
            .collect();
        let has_skills = !skills.is_empty();

        Self {
            worktrees,
            has_rules,
            os: self.os.clone(),
            arch: self.arch.clone(),
            skills,
            has_skills,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize)]
pub struct WorktreeContext {
    pub root_name: String,
    pub abs_path: Arc<Path>,
    pub rules_file: Option<RulesFileContext>,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize)]
pub struct RulesFileContext {
    pub path_in_worktree: Arc<RelPath>,
    pub text: String,
    // This used for opening rules files. TODO: Since it isn't related to prompt templating, this
    // should be moved elsewhere.
    #[serde(skip)]
    pub project_entry_id: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_skills::{Skill, SkillSource};
    use std::path::PathBuf;

    #[test]
    fn test_project_context_does_not_filter_by_budget() {
        // The budget is enforced upstream in `agent.rs::select_catalog_skills`
        // so that dropped skills can surface as load errors. ProjectContext
        // should accept whatever summaries it's given.
        let huge_description = "x".repeat(60 * 1024);
        let skill = Skill {
            name: "oversized".to_string(),
            description: huge_description.clone(),
            source: SkillSource::Global,
            directory_path: PathBuf::from("/skills/oversized"),
            skill_file_path: PathBuf::from("/skills/oversized/SKILL.md"),
            load_warnings: Vec::new(),
            disable_model_invocation: false,
            embedded_body: None,
        };
        let summary = SkillSummary::from(&skill);

        let context = ProjectContext::new(vec![]).with_skills(vec![summary]);
        assert_eq!(context.skills.len(), 1);
        assert_eq!(context.skills[0].description, huge_description);
    }

    #[test]
    fn test_empty_skills_sets_has_skills_false() {
        let context = ProjectContext::new(vec![]);
        assert!(!context.has_skills);
        assert!(context.skills.is_empty());
    }

    #[test]
    fn test_scoped_for_rules_filters_rules_and_project_skills_only() {
        let alpha_worktree = WorktreeContext {
            root_name: "alpha".to_string(),
            abs_path: Arc::from(Path::new("/workspace/alpha")),
            rules_file: Some(RulesFileContext {
                path_in_worktree: util::rel_path::rel_path("AGENTS.md").into(),
                text: "alpha rules".to_string(),
                project_entry_id: 1,
            }),
        };
        let tools_worktree = WorktreeContext {
            root_name: "alpha-tools".to_string(),
            abs_path: Arc::from(Path::new("/workspace/alpha-tools")),
            rules_file: Some(RulesFileContext {
                path_in_worktree: util::rel_path::rel_path("AGENTS.md").into(),
                text: "tools rules".to_string(),
                project_entry_id: 2,
            }),
        };
        let zed_worktree = WorktreeContext {
            root_name: "zed".to_string(),
            abs_path: Arc::from(Path::new("/workspace/zed")),
            rules_file: Some(RulesFileContext {
                path_in_worktree: util::rel_path::rel_path("AGENTS.md").into(),
                text: "zed rules".to_string(),
                project_entry_id: 3,
            }),
        };

        let skills = vec![
            SkillSummary {
                name: "global-skill".to_string(),
                description: "global".to_string(),
                location: "/home/user/.agents/skills/global-skill/SKILL.md".to_string(),
            },
            SkillSummary {
                name: "tools-skill".to_string(),
                description: "tools".to_string(),
                location: "/workspace/alpha-tools/.agents/skills/tools-skill/SKILL.md".to_string(),
            },
            SkillSummary {
                name: "gpui-test".to_string(),
                description: "zed".to_string(),
                location: "/workspace/zed/.agents/skills/gpui-test/SKILL.md".to_string(),
            },
        ];

        let context = ProjectContext::new(vec![alpha_worktree, tools_worktree, zed_worktree])
            .with_skills(skills);

        let scoped = context.scoped_for_rules(|root| {
            matches!(
                root.file_name().and_then(|name| name.to_str()),
                Some("alpha" | "alpha-tools")
            )
        });

        assert_eq!(scoped.worktrees.len(), 3);
        assert!(scoped.worktrees[0].rules_file.is_some());
        assert!(scoped.worktrees[1].rules_file.is_some());
        assert!(scoped.worktrees[2].rules_file.is_none());
        assert!(scoped.has_rules);

        let skill_names: Vec<&str> = scoped.skills().iter().map(|s| s.name.as_str()).collect();
        assert_eq!(skill_names, vec!["global-skill", "tools-skill"]);
        assert!(scoped.has_skills());

        let none_scoped = context.scoped_for_rules(|_| false);
        assert_eq!(none_scoped.worktrees.len(), 3);
        assert!(!none_scoped.has_rules);
        let none_skill_names: Vec<&str> = none_scoped
            .skills()
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(none_skill_names, vec!["global-skill"]);
        assert!(none_scoped.has_skills());
    }

    // Hidden-skill filtering used to live here, but it's now the
    // responsibility of `select_catalog_skills` in `agent.rs`, which is the
    // single source of truth for which skills enter the catalog.
    // `ProjectContext::new` simply converts whatever skills it receives
    // into summaries, so there's no behavior left to test at this layer.
}
