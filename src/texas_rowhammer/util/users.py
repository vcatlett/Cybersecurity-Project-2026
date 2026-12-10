import pwd
import grp

def get_linux_users_and_groups():
    print(f"{'Username':<20} | {'Primary Group':<15} | {'Secondary Groups'}")
    print("-" * 60)
    
    # Iterate through all local users in the passwd database
    for user_info in pwd.getpwall(): #
        username = user_info.pw_name
        primary_gid = user_info.pw_gid
        
        # Get primary group name
        try:
            primary_group = grp.getgrgid(primary_gid).gr_name #
        except KeyError:
            primary_group = str(primary_gid)
            
        # Find secondary group memberships
        secondary_groups = []
        for group in grp.getgrall():
            if username in group.gr_mem:
                secondary_groups.append(group.gr_name)
                
        groups_str = ", ".join(secondary_groups) if secondary_groups else "None"
        print(f"{username:<20} | {primary_group:<20} | {groups_str}")

if __name__ == "__main__":
    get_linux_users_and_groups()
